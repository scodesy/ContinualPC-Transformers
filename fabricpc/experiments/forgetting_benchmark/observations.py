"""Canonical observations and the performance matrix derived from them.

An *observation* is one recorded score: "after training on this many tasks, this
task scored this value". The :class:`ObservationStore` is the only place scores
are kept. The performance matrix A(i, j) is not stored; it is built from the
observations on demand, so every metric and export reads the same data and a
cell that was never measured stays ``None`` (missing), never 0.

Stage means "number of tasks trained when the score was taken", matching the
Task 1 notation: A(i, j) is the score on task Tj after training through Ti.

Three kinds of observation exist, all validated against the protocol schedule:

* ``BASELINE``  - initial model, before any training (stage 0): B(j).
* ``PRE_TASK``  - right before training Tj, after T1..T(j-1): A(j-1, j).
* ``POST_TASK`` - after training through Ti, for tasks T1..Ti: A(i, j).

Only ``POST_TASK`` observations form the matrix. The baseline and the pre-task
scores stay separate because forward transfer reads them separately.

One store holds one metric: the one configured in the protocol (name and
direction). Observations carry no metric name, so scores for different metrics
(for example accuracy and loss from the same evaluation) belong in separate
stores, each built from its own protocol.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    validate_task_names,
)


class Phase(str, Enum):
    """Why a score was taken."""

    BASELINE = "baseline"
    PRE_TASK = "pre_task"
    POST_TASK = "post_task"


def _as_finite_float(value: object, what: str = "value") -> float:
    """Convert a real number (int, float, numpy scalar) to a finite float.

    Booleans are rejected even though ``bool`` is a subclass of ``int``.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(
            f"{what} must be a real number, got {value!r} ({type(value).__name__})."
        )
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{what} must be finite, got {value!r}.")
    return result


@dataclass(frozen=True)
class Observation:
    """One recorded score.

    Attributes:
        phase: Why the score was taken.
        stage: Number of tasks trained when it was taken (0 for the baseline).
        task_name: The task that was evaluated.
        value: The raw metric value, exactly as the evaluation returned it.
    """

    phase: Phase
    stage: int
    task_name: str
    value: float

    def __post_init__(self) -> None:
        if not isinstance(self.phase, Phase):
            raise TypeError(f"phase must be a Phase, got {self.phase!r}.")
        if (
            isinstance(self.stage, bool)
            or not isinstance(self.stage, int)
            or self.stage < 0
        ):
            raise TypeError(
                f"stage must be an int >= 0, got {self.stage!r} "
                f"({type(self.stage).__name__})."
            )
        if not isinstance(self.task_name, str) or not self.task_name:
            raise ValueError(
                f"task_name must be a non-empty string, got {self.task_name!r}."
            )
        if not isinstance(self.value, float) or not math.isfinite(self.value):
            raise TypeError(
                f"value must be a finite float, got {self.value!r}; "
                "ObservationStore.record converts numbers for you."
            )


@dataclass(frozen=True)
class PerformanceMatrix:
    """The post-task matrix A(i, j), with missing cells kept as ``None``.

    ``rows[i - 1][j - 1]`` is A(i, j): row i is the training stage, column j is
    the evaluated task. :meth:`get` takes the same 1-based i and j used in the
    Task 1 formulas, so metric code can read like the equations.
    """

    task_names: Tuple[str, ...]
    rows: Tuple[Tuple[Optional[float], ...], ...]

    def __post_init__(self) -> None:
        validate_task_names(self.task_names)
        if not isinstance(self.rows, tuple) or not all(
            isinstance(row, tuple) for row in self.rows
        ):
            raise TypeError("rows must be a tuple of tuples, one row per stage.")
        n = len(self.task_names)
        if len(self.rows) != n or any(len(row) != n for row in self.rows):
            raise ValueError(f"rows must be an {n} x {n} grid, one row per stage.")
        for i, row in enumerate(self.rows, start=1):
            for j, value in enumerate(row, start=1):
                if value is not None:
                    _as_finite_float(value, f"A({i}, {j})")

    @property
    def num_tasks(self) -> int:
        return len(self.task_names)

    def get(self, stage: int, task: int) -> Optional[float]:
        """A(stage, task) with 1-based indices; ``None`` if never measured."""
        self._check_index("stage", stage)
        self._check_index("task", task)
        return self.rows[stage - 1][task - 1]

    def scaled(self, factor: float) -> PerformanceMatrix:
        """A copy with every measured value multiplied by ``factor``.

        Missing cells stay missing. Scaling by ``Direction.sign`` makes
        lower-is-better metrics "higher is better" for the Task 1 formulas.
        ``factor`` must be a finite real number (not a bool), and the scaled
        values must stay finite.
        """
        factor = _as_finite_float(factor, "factor")
        return PerformanceMatrix(
            task_names=self.task_names,
            rows=tuple(
                tuple(None if v is None else v * factor for v in row)
                for row in self.rows
            ),
        )

    def _check_index(self, name: str, index: int) -> None:
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError(
                f"{name} must be an int, got {index!r} ({type(index).__name__})."
            )
        if not 1 <= index <= self.num_tasks:
            raise ValueError(
                f"{name} must be between 1 and {self.num_tasks}, got {index}."
            )


class ObservationStore:
    """Validated, append-only record of scores for one benchmark run.

    Every observation must be one the protocol schedules, so a score for a task
    that was not yet learned, or a baseline when forward transfer is off, is
    rejected immediately. Recording the same cell twice with the same value is
    harmless; with a different value it is an error, never overwritten or
    averaged.

    Recording is atomic: all validation happens before the first write, so a
    rejected score leaves the store exactly as it was.
    """

    def __init__(self, protocol: BenchmarkProtocol) -> None:
        self._protocol = protocol
        self._values: Dict[Tuple[Phase, int, str], float] = {}

    @property
    def protocol(self) -> BenchmarkProtocol:
        return self._protocol

    def __len__(self) -> int:
        return len(self._values)

    @property
    def observations(self) -> Tuple[Observation, ...]:
        """Every recorded observation, in the order it was recorded."""
        return tuple(
            Observation(phase, stage, task_name, value)
            for (phase, stage, task_name), value in self._values.items()
        )

    def record(
        self, phase: Phase, stage: int, task_name: str, value: float
    ) -> Observation:
        """Validate and store one score; return the stored observation."""
        # Validate everything first; nothing is written until every check passes.
        observation = Observation(phase, stage, task_name, _as_finite_float(value))
        self._check_scheduled(observation)
        key = (phase, stage, task_name)
        existing = self._values.get(key)
        if existing is None:
            self._values[key] = observation.value
        elif existing != observation.value:
            raise ValueError(
                f"conflicting duplicate for {phase.value} stage {stage} task "
                f"{task_name!r}: already recorded {existing!r}, got "
                f"{observation.value!r}."
            )
        return observation

    def get(self, phase: Phase, stage: int, task_name: str) -> Optional[float]:
        """The recorded value for a cell, or ``None`` if it was not recorded."""
        return self._values.get((phase, stage, task_name))

    def performance_matrix(self) -> PerformanceMatrix:
        """A(i, j) built from the POST_TASK observations; unmeasured is ``None``."""
        names = self._protocol.task_names
        rows = tuple(
            tuple(self._values.get((Phase.POST_TASK, i, name)) for name in names)
            for i in range(1, len(names) + 1)
        )
        return PerformanceMatrix(task_names=names, rows=rows)

    def baseline_scores(self) -> Dict[str, float]:
        """Initial-model scores B(j) that were recorded, keyed by task name."""
        scores = {}
        for name in self._protocol.task_names:
            value = self._values.get((Phase.BASELINE, 0, name))
            if value is not None:
                scores[name] = value
        return scores

    def pre_task_scores(self) -> Dict[str, float]:
        """Scores A(j-1, j) taken right before training Tj, keyed by task name."""
        scores = {}
        for j, name in enumerate(self._protocol.task_names, start=1):
            value = self._values.get((Phase.PRE_TASK, j - 1, name))
            if value is not None:
                scores[name] = value
        return scores

    def _check_scheduled(self, observation: Observation) -> None:
        protocol = self._protocol
        name, stage = observation.task_name, observation.stage
        if name not in protocol.task_names:
            raise ValueError(
                f"Unknown task {name!r}; protocol tasks: {list(protocol.task_names)}."
            )
        n = protocol.num_tasks
        if observation.phase is Phase.BASELINE:
            scheduled = protocol.baseline_tasks if stage == 0 else ()
        elif observation.phase is Phase.PRE_TASK:
            # Scored right before training T(stage + 1).
            scheduled = (
                protocol.tasks_evaluated_before(stage + 1) if 1 <= stage < n else ()
            )
        else:
            scheduled = protocol.tasks_evaluated_after(stage) if 1 <= stage <= n else ()
        if name not in scheduled:
            raise ValueError(
                f"{observation.phase.value} observation for task {name!r} at "
                f"stage {stage} is not part of the evaluation schedule "
                f"(scheduled there: {list(scheduled)})."
            )
