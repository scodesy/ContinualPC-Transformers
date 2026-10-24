"""Sequential benchmark runner.

Runs the tasks T1 -> T2 -> ... -> TN of a :class:`BenchmarkProtocol` in order,
records every score in an :class:`ObservationStore`, and computes the Task 1
metrics. The runner knows nothing about models or training code. It is given
two plain functions:

* ``train_fn(state, task_name, stage) -> new_state`` trains on one task, starting
  from ``state`` (the model parameters so far), and returns the updated state.
* ``eval_fn(state, task_name) -> float`` scores the model on that task's fixed
  held-out evaluation data and returns the metric value.

Because the state returned by one training call is the state passed to the next,
model parameters always carry across tasks. Optimizer state is the training
function's business: the supported policy is ``reset_each_task``, which the
adapter achieves by starting every training call with a fresh optimizer state.

Schedule, taken from the protocol:

1. If forward transfer is measured, score the initial model on T2 .. TN (the
   baseline B(j)) before any training.
2. For each stage i = 1 .. N:
   a. If forward transfer is measured and i >= 2, score task Ti before training
      it (A(i-1, i)).
   b. Train task Ti.
   c. Score tasks T1 .. Ti.

If anything fails the run stops with :class:`BenchmarkRunError`, which names the
stage, task and phase and carries the observations recorded so far. No result
is returned for an incomplete run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional

from fabricpc.experiments.forgetting_benchmark.metrics import (
    BenchmarkMetrics,
    compute_metrics,
)
from fabricpc.experiments.forgetting_benchmark.observations import (
    ObservationStore,
    Phase,
)
from fabricpc.experiments.forgetting_benchmark.protocol import BenchmarkProtocol

TrainFn = Callable[[Any, str, int], Any]
EvalFn = Callable[[Any, str], float]

TRAINING_PHASE = "training"


class BenchmarkRunError(Exception):
    """A run stopped because training or evaluation failed.

    Attributes:
        stage: The training stage being processed (0 for the baseline).
        task_name: The task being trained or scored.
        phase: "training", or the observation phase being scored
            ("baseline", "pre_task" or "post_task").
        partial_store: Everything recorded before the failure, for inspection.
            It is not a finished benchmark result.
    """

    def __init__(
        self,
        message: str,
        *,
        stage: int,
        task_name: str,
        phase: str,
        partial_store: ObservationStore,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.task_name = task_name
        self.phase = phase
        self.partial_store = partial_store


@dataclass(frozen=True)
class BenchmarkRun:
    """The outcome of a completed benchmark run.

    Attributes:
        store: Every recorded observation, with its protocol.
        metrics: The Task 1 metrics computed from the store.
        metadata: JSON-friendly experiment metadata supplied by the caller
            (seed, model initialization, training budget, and so on).
        final_state: The model state after the last task. It is returned for
            the caller's use and is not part of the serialized result.
    """

    store: ObservationStore
    metrics: BenchmarkMetrics
    metadata: Dict[str, Any]
    final_state: Any


def _json_safe(value: Any, path: str, active: set) -> Any:
    """Return a copy of ``value`` made only of plain JSON types.

    Walks the whole structure, so a problem deep inside is reported with its
    path (for example ``metadata['train']['opts']``) instead of being silently
    changed, as ``json.dumps`` would do to a non-string key. Tuples become
    lists. Raises ``TypeError`` for NaN or infinity, unsupported types,
    non-string keys and circular references.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TypeError(
                f"{path} is {value!r}, which is not JSON-serializable "
                "(NaN and infinity are not allowed)."
            )
        return float(value)
    if isinstance(value, (list, tuple, Mapping)):
        if id(value) in active:
            raise TypeError(f"{path} contains a circular reference.")
        active.add(id(value))
        try:
            if isinstance(value, Mapping):
                copy: Dict[str, Any] = {}
                for key, item in value.items():
                    if not isinstance(key, str):
                        raise TypeError(
                            f"{path} has a non-string key {key!r} "
                            f"({type(key).__name__}); keys must be strings."
                        )
                    copy[key] = _json_safe(item, f"{path}[{key!r}]", active)
                return copy
            return [
                _json_safe(item, f"{path}[{i}]", active) for i, item in enumerate(value)
            ]
        finally:
            active.discard(id(value))
    raise TypeError(
        f"{path} is a {type(value).__name__}, which is not JSON-serializable "
        "(use str, int, float, bool, None, list or dict)."
    )


def _checked_metadata(metadata: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return an independent plain-JSON copy of ``metadata``, or raise TypeError."""
    if metadata is None:
        return {}
    if not isinstance(metadata, Mapping):
        raise TypeError(f"metadata must be a dict, got {type(metadata).__name__}.")
    return _json_safe(metadata, "metadata", set())


def run_benchmark(
    protocol: BenchmarkProtocol,
    train_fn: TrainFn,
    eval_fn: EvalFn,
    initial_state: Any,
    metadata: Optional[Mapping[str, Any]] = None,
) -> BenchmarkRun:
    """Run the protocol's task sequence and return the recorded results.

    Args:
        protocol: Tasks, order, metric, direction and evaluation schedule.
        train_fn: ``(state, task_name, stage) -> new_state``.
        eval_fn: ``(state, task_name) -> metric value``.
        initial_state: The model state before any training.
        metadata: Optional JSON-friendly experiment metadata to keep with the
            result. It is validated before any training starts.

    Raises:
        BenchmarkRunError: If training or evaluation fails, or a score is
            invalid (for example NaN).
    """
    if not isinstance(protocol, BenchmarkProtocol):
        raise TypeError(f"protocol must be a BenchmarkProtocol, got {protocol!r}.")
    if not callable(train_fn) or not callable(eval_fn):
        raise TypeError("train_fn and eval_fn must be callable.")
    checked_metadata = _checked_metadata(metadata)

    store = ObservationStore(protocol)

    def score(state: Any, phase: Phase, obs_stage: int, run_stage: int, task: str):
        try:
            value = eval_fn(state, task)
            store.record(phase, obs_stage, task, value)
        except Exception as exc:
            raise BenchmarkRunError(
                f"benchmark failed while evaluating task {task!r} "
                f"({phase.value}, stage {run_stage}): {type(exc).__name__}: {exc} "
                f"({len(store)} observations had been recorded)",
                stage=run_stage,
                task_name=task,
                phase=phase.value,
                partial_store=store,
            ) from exc

    state = initial_state

    # 1. Initial-model baseline B(j), before any training.
    for name in protocol.baseline_tasks:
        score(state, Phase.BASELINE, 0, 0, name)

    for stage in range(1, protocol.num_tasks + 1):
        task = protocol.task_names[stage - 1]

        # 2a. Future task scored right before it is trained: A(stage - 1, stage).
        for name in protocol.tasks_evaluated_before(stage):
            score(state, Phase.PRE_TASK, stage - 1, stage, name)

        # 2b. Train this task, carrying the model state forward.
        try:
            new_state = train_fn(state, task, stage)
            if new_state is None:
                raise ValueError("train_fn returned None; it must return the new state")
        except Exception as exc:
            raise BenchmarkRunError(
                f"benchmark failed while training task {task!r} (stage {stage}): "
                f"{type(exc).__name__}: {exc} "
                f"({len(store)} observations had been recorded)",
                stage=stage,
                task_name=task,
                phase=TRAINING_PHASE,
                partial_store=store,
            ) from exc
        state = new_state

        # 2c. Score every task learned so far: A(stage, 1) .. A(stage, stage).
        for name in protocol.tasks_evaluated_after(stage):
            score(state, Phase.POST_TASK, stage, stage, name)

    return BenchmarkRun(
        store=store,
        metrics=compute_metrics(store),
        metadata=checked_metadata,
        final_state=state,
    )
