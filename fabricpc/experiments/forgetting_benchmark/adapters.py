"""Adapters between the benchmark runner and FabricPC training code.

This is the only module in the package that touches FabricPC's training
functions, and it imports them lazily, so the rest of the package (and tests
that inject fake training functions) work without them.

:class:`AutoregressiveAdapter` wraps ``train_autoregressive`` and
``evaluate_autoregressive`` as the two plain functions the runner expects.

* Model parameters flow through ``train``: it receives the parameters so far and
  returns the trained parameters.
* Optimizer state is reset for every task. The adapter passes the same optax
  optimizer to every call and never passes any optimizer state, so the policy
  relies on ``train_autoregressive`` initializing its optimizer state at the
  start of each call. As a consequence, learning-rate schedules also restart
  for every task.
* Each task has a held-out evaluation loader that must yield the same batches
  in the same order on every pass, so every evaluation of a task sees the same
  data. The adapter can only check what a loader declares: one that sets
  ``shuffle=True`` is rejected, and one with no ``shuffle`` attribute is accepted
  on trust. It cannot verify determinism (for example randomness inside a custom
  loader), so providing a deterministic evaluation loader is the caller's
  responsibility.
* A loader with no batches is rejected up front, and so is an evaluation result
  that processed no batches: ``evaluate_autoregressive`` would report loss 0 and
  perplexity 1.0 for it, which looks like a perfect model.
* Random keys are derived from one base key: training stage i always uses the
  same key, and evaluating a given task always uses the same key (derived from
  the task's name, so it does not depend on task order), so scores of one task
  at different stages are comparable.
* The metric is picked from the evaluation result by ``metric_key``. Its name
  and direction are checked against the protocol, so a perplexity cannot be
  labeled higher-is-better by mistake.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Any, Callable, Collection, Dict, Mapping, Optional, Tuple

from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)
from fabricpc.experiments.forgetting_benchmark.runner import (
    BenchmarkRun,
    run_benchmark,
)

# Directions for metric names whose meaning is fixed, used to catch a protocol
# that labels a known metric the wrong way round.
_KNOWN_DIRECTIONS = {
    "accuracy": Direction.HIGHER_IS_BETTER,
    "perplexity": Direction.LOWER_IS_BETTER,
    "loss": Direction.LOWER_IS_BETTER,
}


def _stable_task_id(task_name: str) -> int:
    """A deterministic 31-bit integer for a task name, used to derive its key."""
    return zlib.crc32(task_name.encode("utf-8")) & 0x7FFFFFFF


def _batch_count(loader: Any) -> Optional[int]:
    """The number of batches a loader yields, or ``None`` if it cannot say."""
    try:
        return len(loader)
    except TypeError:
        return None


@dataclass(frozen=True)
class TaskData:
    """The data for one task.

    Attributes:
        train_loader: Yields training batches for this task.
        eval_loader: Yields the held-out evaluation batches for this task. It
            must yield the same batches in the same order on every pass. The
            adapter rejects ``shuffle=True`` but cannot verify this for a
            loader that does not declare ``shuffle``.
    """

    train_loader: Any
    eval_loader: Any


class AutoregressiveAdapter:
    """Connects ``train_autoregressive`` / ``evaluate_autoregressive`` to the runner.

    Args:
        structure: The graph structure the model was built with.
        optimizer: An optax optimizer, reused for every task (state is reset by
            ``train_autoregressive`` at the start of each call).
        tasks: Task name -> :class:`TaskData` (see there for what is expected
            of the evaluation loader).
        train_config: Passed to ``train_autoregressive``; must contain
            ``num_epochs``.
        metric_key: Which entry of the evaluation result to record, e.g.
            ``"perplexity"``.
        rng_key: Base JAX random key for the whole run.
        eval_config: Passed to ``evaluate_autoregressive``. Defaults to the
            training config's ``use_causal_mask`` (True if absent).
        verbose: Whether training prints progress.
        train_fn, eval_fn: Replace the FabricPC functions (used in tests).
        fold_in: Replaces ``jax.random.fold_in`` (used in tests).

    Optimizer hyperparameters (for example the learning rate) are not recorded
    automatically; pass them in the run metadata.
    """

    def __init__(
        self,
        structure: Any,
        optimizer: Any,
        tasks: Mapping[str, TaskData],
        train_config: Mapping[str, Any],
        *,
        metric_key: str,
        rng_key: Any,
        eval_config: Optional[Mapping[str, Any]] = None,
        verbose: bool = False,
        train_fn: Optional[Callable[..., Any]] = None,
        eval_fn: Optional[Callable[..., Any]] = None,
        fold_in: Optional[Callable[[Any, int], Any]] = None,
    ) -> None:
        if not isinstance(tasks, Mapping) or len(tasks) == 0:
            raise ValueError("tasks must be a non-empty mapping of name -> TaskData.")
        for name, data in tasks.items():
            if not isinstance(name, str) or not name:
                raise ValueError(f"task names must be non-empty strings, got {name!r}.")
            if not isinstance(data, TaskData):
                raise TypeError(f"tasks[{name!r}] must be a TaskData, got {data!r}.")
            if getattr(data.eval_loader, "shuffle", False):
                raise ValueError(
                    f"the evaluation loader for task {name!r} shuffles; use "
                    "shuffle=False so every evaluation sees the same held-out data."
                )
            for role, loader in (
                ("training", data.train_loader),
                ("evaluation", data.eval_loader),
            ):
                if _batch_count(loader) == 0:
                    raise ValueError(
                        f"the {role} loader for task {name!r} has no batches "
                        "(is the dataset smaller than one batch?)."
                    )
        if not isinstance(train_config, Mapping) or "num_epochs" not in train_config:
            raise ValueError("train_config must be a mapping containing 'num_epochs'.")
        if not isinstance(metric_key, str) or not metric_key:
            raise ValueError(
                f"metric_key must be a non-empty string, got {metric_key!r}."
            )
        if eval_config is None:
            eval_config = {"use_causal_mask": train_config.get("use_causal_mask", True)}
        if not isinstance(eval_config, Mapping):
            raise TypeError(f"eval_config must be a mapping, got {eval_config!r}.")

        if train_fn is None or eval_fn is None:
            from fabricpc.training.train_autoregressive import (
                evaluate_autoregressive,
                train_autoregressive,
            )

            if train_fn is None:
                train_fn = train_autoregressive
            if eval_fn is None:
                eval_fn = evaluate_autoregressive
        if fold_in is None:
            import jax

            fold_in = jax.random.fold_in

        self._structure = structure
        self._optimizer = optimizer
        self._tasks = dict(tasks)
        self._train_config = dict(train_config)
        self._eval_config = dict(eval_config)
        self._metric_key = metric_key
        self._verbose = verbose
        self._train_fn = train_fn
        self._eval_fn = eval_fn
        self._fold_in = fold_in
        self._train_key = fold_in(rng_key, 0)
        self._eval_key = fold_in(rng_key, 1)

    @property
    def metric_key(self) -> str:
        return self._metric_key

    @property
    def task_names(self) -> Tuple[str, ...]:
        return tuple(self._tasks)

    def require_tasks(self, task_names: Collection[str]) -> None:
        """Raise if any of ``task_names`` has no data, before anything is trained."""
        missing = [name for name in task_names if name not in self._tasks]
        if missing:
            raise ValueError(
                f"no data for tasks {missing}; the adapter has {list(self._tasks)}."
            )

    def describe(self) -> Dict[str, Any]:
        """JSON-friendly description, recorded as run metadata."""
        return {
            "adapter": "autoregressive",
            "metric_key": self._metric_key,
            "task_names": list(self._tasks),
            "train_config": dict(self._train_config),
            "eval_config": dict(self._eval_config),
            "verbose": self._verbose,
            "optimizer_state_policy": "reset_each_task",
        }

    def train(self, params: Any, task_name: str, stage: int) -> Any:
        """Train on ``task_name`` starting from ``params``; return the new params."""
        data = self._data(task_name)
        key = self._fold_in(self._train_key, stage)
        trained_params, _energy_history, _epoch_results = self._train_fn(
            params,
            self._structure,
            data.train_loader,
            self._optimizer,
            dict(self._train_config),
            key,
            verbose=self._verbose,
        )
        return trained_params

    def evaluate(self, params: Any, task_name: str) -> float:
        """Score ``params`` on the task's evaluation data."""
        data = self._data(task_name)
        key = self._fold_in(self._eval_key, _stable_task_id(task_name))
        metrics = self._eval_fn(
            params,
            self._structure,
            data.eval_loader,
            dict(self._eval_config),
            key,
        )
        if self._metric_key not in metrics:
            raise ValueError(
                f"evaluation result has no metric {self._metric_key!r}; "
                f"available: {sorted(metrics)}."
            )
        if "num_batches" in metrics and metrics["num_batches"] == 0:
            raise ValueError(
                f"evaluating task {task_name!r} processed no batches, so its "
                "scores are meaningless (the evaluation data is smaller than "
                "one batch)."
            )
        value = metrics[self._metric_key]
        shape = getattr(value, "shape", None)
        if shape is not None:
            # NumPy and JAX scalars are not plain Python numbers; convert them,
            # and refuse anything that is not a single value.
            if tuple(shape) != ():
                raise ValueError(
                    f"metric {self._metric_key!r} must be a single number, "
                    f"got an array of shape {tuple(shape)}."
                )
            value = value.item()
        return value

    def _data(self, task_name: str) -> TaskData:
        if task_name not in self._tasks:
            raise ValueError(
                f"unknown task {task_name!r}; the adapter has {list(self._tasks)}."
            )
        return self._tasks[task_name]


def run_autoregressive_benchmark(
    protocol: BenchmarkProtocol,
    adapter: AutoregressiveAdapter,
    initial_params: Any,
    metadata: Optional[Mapping[str, Any]] = None,
) -> BenchmarkRun:
    """Run a protocol with an :class:`AutoregressiveAdapter`.

    Before any training it checks that the adapter has data for every task and
    that the protocol's metric matches the adapter's ``metric_key`` and, for a
    known metric (accuracy, perplexity, loss), its direction. The adapter's
    description is stored in the run metadata under ``"adapter"``.
    """
    if not isinstance(protocol, BenchmarkProtocol):
        raise TypeError(f"protocol must be a BenchmarkProtocol, got {protocol!r}.")
    if not isinstance(adapter, AutoregressiveAdapter):
        raise TypeError(f"adapter must be an AutoregressiveAdapter, got {adapter!r}.")
    adapter.require_tasks(protocol.task_names)
    if protocol.metric_name != adapter.metric_key:
        raise ValueError(
            f"protocol metric {protocol.metric_name!r} does not match the "
            f"adapter's metric_key {adapter.metric_key!r}."
        )
    expected = _KNOWN_DIRECTIONS.get(protocol.metric_name)
    if expected is not None and protocol.metric_direction is not expected:
        raise ValueError(
            f"metric {protocol.metric_name!r} is {expected.value} but the "
            f"protocol says {protocol.metric_direction.value}."
        )
    if metadata is None:
        combined: Dict[str, Any] = {}
    elif not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a mapping, got {type(metadata).__name__}.")
    else:
        combined = dict(metadata)
    if "adapter" in combined:
        raise ValueError("metadata must not use the reserved key 'adapter'.")
    combined["adapter"] = adapter.describe()
    return run_benchmark(
        protocol, adapter.train, adapter.evaluate, initial_params, combined
    )
