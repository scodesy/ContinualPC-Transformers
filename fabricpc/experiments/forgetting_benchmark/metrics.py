"""Task 1 metrics computed from the recorded performance data.

All functions are pure: they read a :class:`PerformanceMatrix` (and, for forward
transfer, the pre-task and baseline scores) and return :class:`MetricResult`
objects. They import no model or JAX code and never change the evaluation.

Notation (1-based, as in the Task 1 document): A(i, j) is the score on task Tj
after training through Ti, and N is the number of tasks.

* Per-task forgetting   F(j) = max over k in {j, ..., N-1} of A(k, j) - A(N, j)
* Average forgetting    F_avg = mean of F(j) for j = 1 .. N-1
* Final average         P_final = mean of A(N, j) for j = 1 .. N
                        (called ACC only when the metric is accuracy)
* Backward transfer     BWT = mean of A(N, j) - A(j, j) for j = 1 .. N-1
* Forward transfer      FWT = mean of A(j-1, j) - B(j) for j = 2 .. N,
                        where B(j) is the initial-model score on task Tj

Metric direction. The formulas above assume higher is better. For a
lower-is-better metric (perplexity, loss) every score is first multiplied by
``Direction.sign`` (-1), so F, BWT and FWT use the same equations and mean the
same thing for every metric: positive forgetting is degradation, negative BWT
is net loss on earlier tasks, positive FWT is helpful transfer. Those results
are in the metric's units on this sign-aligned scale (``space="normalized"``).
The final average is a level, not a change, so it stays in the metric's own raw
units (``space="raw"``), for example mean perplexity.

Availability. A metric is computed only when every score it needs was measured.
Otherwise it is reported as unavailable with a reason that names the missing
scores. Nothing is ever replaced by 0 and no subset is averaged. Forgetting,
BWT and FWT also need at least two tasks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from fabricpc.experiments.forgetting_benchmark.observations import (
    ObservationStore,
    PerformanceMatrix,
    _as_finite_float,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    Direction,
    validate_task_names,
)

SPACE_RAW = "raw"
SPACE_NORMALIZED = "normalized"
_SPACES = (SPACE_RAW, SPACE_NORMALIZED)

ACCURACY_METRIC_NAME = "accuracy"


class Status(str, Enum):
    """Whether a metric could be computed."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class MetricResult:
    """One computed metric, or the reason it could not be computed.

    Attributes:
        name: Metric name, e.g. "forgetting" or "backward_transfer".
        status: Available, or unavailable because required scores are missing.
        value: The number when available; always ``None`` when unavailable.
        reason: Why it is unavailable; always ``None`` when available.
        task_name: The task a per-task metric refers to, else ``None``.
        space: "normalized" (sign-aligned, higher is better) or "raw".
    """

    name: str
    status: Status
    value: Optional[float] = None
    reason: Optional[str] = None
    task_name: Optional[str] = None
    space: str = SPACE_NORMALIZED

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError(f"name must be a non-empty string, got {self.name!r}.")
        if not isinstance(self.status, Status):
            raise TypeError(f"status must be a Status, got {self.status!r}.")
        if self.space not in _SPACES:
            raise ValueError(
                f"space must be one of {list(_SPACES)}, got {self.space!r}."
            )
        if self.task_name is not None and (
            not isinstance(self.task_name, str) or not self.task_name
        ):
            raise ValueError("task_name must be None or a non-empty string.")
        if self.status is Status.AVAILABLE:
            if not isinstance(self.value, float) or not math.isfinite(self.value):
                raise TypeError(
                    f"an available metric needs a finite float value, got {self.value!r}."
                )
            if self.reason is not None:
                raise ValueError("an available metric must not have a reason.")
        else:
            if self.value is not None:
                raise ValueError("an unavailable metric must not have a value.")
            if not isinstance(self.reason, str) or not self.reason:
                raise ValueError("an unavailable metric needs a reason.")

    @property
    def available(self) -> bool:
        return self.status is Status.AVAILABLE

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly form; an unavailable value is ``None`` (null)."""
        return {
            "name": self.name,
            "task_name": self.task_name,
            "status": self.status.value,
            "value": self.value,
            "reason": self.reason,
            "space": self.space,
        }


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Every Task 1 metric for one run.

    ``acc`` is set only when the configured metric is accuracy; for any other
    metric the same number is reported as ``final_average_performance`` only.
    """

    metric_name: str
    metric_direction: Direction
    per_task_forgetting: Tuple[MetricResult, ...]
    average_forgetting: MetricResult
    final_average_performance: MetricResult
    backward_transfer: MetricResult
    forward_transfer: MetricResult
    acc: Optional[MetricResult] = None

    def all_results(self) -> Tuple[MetricResult, ...]:
        """Every result in a fixed order, convenient for tables and CSV."""
        results: List[MetricResult] = list(self.per_task_forgetting)
        results.append(self.average_forgetting)
        results.append(self.final_average_performance)
        if self.acc is not None:
            results.append(self.acc)
        results.append(self.backward_transfer)
        results.append(self.forward_transfer)
        return tuple(results)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "metric_direction": self.metric_direction.value,
            "metrics": [result.to_dict() for result in self.all_results()],
        }


def _available(
    name: str, value: float, space: str, task_name: Optional[str] = None
) -> MetricResult:
    if not math.isfinite(value):
        return _unavailable(
            name, "the result is not finite (numeric overflow)", space, task_name
        )
    return MetricResult(name, Status.AVAILABLE, float(value), None, task_name, space)


def _unavailable(
    name: str, reason: str, space: str, task_name: Optional[str] = None
) -> MetricResult:
    return MetricResult(name, Status.UNAVAILABLE, None, reason, task_name, space)


def _check_matrix_and_direction(matrix: object, direction: object) -> None:
    if not isinstance(matrix, PerformanceMatrix):
        raise TypeError(f"matrix must be a PerformanceMatrix, got {matrix!r}.")
    if not isinstance(direction, Direction):
        raise TypeError(f"direction must be a Direction, got {direction!r}.")


def _missing_cells(
    matrix: PerformanceMatrix, cells: Sequence[Tuple[int, int]]
) -> List[str]:
    return [f"A({i}, {j})" for i, j in cells if matrix.get(i, j) is None]


def _needs_two_tasks(name: str, space: str = SPACE_NORMALIZED) -> MetricResult:
    return _unavailable(
        name, "needs at least 2 tasks (the last task has no later training)", space
    )


def per_task_forgetting(
    matrix: PerformanceMatrix, direction: Direction
) -> Tuple[MetricResult, ...]:
    """F(j) for j = 1 .. N-1, in task order.

    F(j) is the best score task Tj reached at any stage from j to N-1, minus its
    final score. It is not clamped: a negative value means the task ended up
    better than it ever was before the last stage. The last task has no later
    training, so it has no forgetting value. With a single task the result is
    empty.
    """
    _check_matrix_and_direction(matrix, direction)
    scores = matrix.scaled(direction.sign)
    n = scores.num_tasks
    results = []
    for j in range(1, n):
        task = scores.task_names[j - 1]
        missing = _missing_cells(scores, [(k, j) for k in range(j, n + 1)])
        if missing:
            reason = f"missing scores: {', '.join(missing)}"
            results.append(_unavailable("forgetting", reason, SPACE_NORMALIZED, task))
            continue
        best_before_final = max(scores.get(k, j) for k in range(j, n))
        value = best_before_final - scores.get(n, j)
        results.append(_available("forgetting", value, SPACE_NORMALIZED, task))
    return tuple(results)


def average_forgetting(matrix: PerformanceMatrix, direction: Direction) -> MetricResult:
    """F_avg: the mean of F(j) over j = 1 .. N-1.

    Unavailable unless every per-task forgetting value is available. The reason
    lists each unavailable task together with its own reason (the missing cells).
    """
    _check_matrix_and_direction(matrix, direction)
    if matrix.num_tasks < 2:
        return _needs_two_tasks("average_forgetting")
    per_task = per_task_forgetting(matrix, direction)
    unavailable = [r for r in per_task if not r.available]
    if unavailable:
        # Keep each task's own reason so the summary explains itself.
        details = "; ".join(f"{r.task_name} ({r.reason})" for r in unavailable)
        return _unavailable(
            "average_forgetting",
            f"per-task forgetting is unavailable for: {details}",
            SPACE_NORMALIZED,
        )
    total = sum(r.value for r in per_task)
    return _available("average_forgetting", total / len(per_task), SPACE_NORMALIZED)


def final_average_performance(matrix: PerformanceMatrix) -> MetricResult:
    """The mean of A(N, j) over all N tasks, in the metric's raw units.

    This is called ACC only when the metric is accuracy (see ``compute_metrics``).
    """
    if not isinstance(matrix, PerformanceMatrix):
        raise TypeError(f"matrix must be a PerformanceMatrix, got {matrix!r}.")
    n = matrix.num_tasks
    missing = _missing_cells(matrix, [(n, j) for j in range(1, n + 1)])
    if missing:
        return _unavailable(
            "final_average_performance",
            f"missing scores: {', '.join(missing)}",
            SPACE_RAW,
        )
    total = sum(matrix.get(n, j) for j in range(1, n + 1))
    return _available("final_average_performance", total / n, SPACE_RAW)


def backward_transfer(matrix: PerformanceMatrix, direction: Direction) -> MetricResult:
    """BWT: the mean of A(N, j) - A(j, j) over j = 1 .. N-1.

    Compares each earlier task's final score with its score right after it was
    learned. Negative means net degradation on earlier tasks.
    """
    _check_matrix_and_direction(matrix, direction)
    if matrix.num_tasks < 2:
        return _needs_two_tasks("backward_transfer")
    scores = matrix.scaled(direction.sign)
    n = scores.num_tasks
    cells = [(n, j) for j in range(1, n)] + [(j, j) for j in range(1, n)]
    missing = _missing_cells(scores, cells)
    if missing:
        return _unavailable(
            "backward_transfer",
            f"missing scores: {', '.join(missing)}",
            SPACE_NORMALIZED,
        )
    total = sum(scores.get(n, j) - scores.get(j, j) for j in range(1, n))
    return _available("backward_transfer", total / (n - 1), SPACE_NORMALIZED)


def forward_transfer(
    task_names: Tuple[str, ...],
    direction: Direction,
    pre_task_scores: Mapping[str, float],
    baseline_scores: Mapping[str, float],
) -> MetricResult:
    """FWT: the mean of A(j-1, j) - B(j) over j = 2 .. N.

    ``pre_task_scores[name]`` is the score on task ``name`` taken right before
    training it, and ``baseline_scores[name]`` is the initial model's score on
    it. Positive means earlier training helped a task before it was trained.
    """
    validate_task_names(task_names)
    if not isinstance(direction, Direction):
        raise TypeError(f"direction must be a Direction, got {direction!r}.")
    if not isinstance(pre_task_scores, Mapping) or not isinstance(
        baseline_scores, Mapping
    ):
        raise TypeError("pre_task_scores and baseline_scores must be mappings.")
    if len(task_names) < 2:
        return _needs_two_tasks("forward_transfer")
    missing = []
    for j in range(2, len(task_names) + 1):
        name = task_names[j - 1]
        if name not in pre_task_scores:
            missing.append(f"A({j - 1}, {j}) (pre-task score for {name})")
        if name not in baseline_scores:
            missing.append(f"B({j}) (baseline for {name})")
    if missing:
        return _unavailable(
            "forward_transfer",
            f"missing scores: {', '.join(missing)}",
            SPACE_NORMALIZED,
        )
    # Scores from an ObservationStore are already validated; check the rest too.
    pre = {
        name: _as_finite_float(pre_task_scores[name], f"pre_task_scores[{name!r}]")
        for name in task_names[1:]
    }
    base = {
        name: _as_finite_float(baseline_scores[name], f"baseline_scores[{name!r}]")
        for name in task_names[1:]
    }
    sign = direction.sign
    terms = [sign * pre[name] - sign * base[name] for name in task_names[1:]]
    return _available(
        "forward_transfer", sum(terms) / (len(task_names) - 1), SPACE_NORMALIZED
    )


def compute_metrics(store: ObservationStore) -> BenchmarkMetrics:
    """Compute every Task 1 metric from a store, using its protocol's direction."""
    if not isinstance(store, ObservationStore):
        raise TypeError(f"store must be an ObservationStore, got {store!r}.")
    protocol = store.protocol
    direction = protocol.metric_direction
    matrix = store.performance_matrix()

    final = final_average_performance(matrix)
    acc = None
    if protocol.metric_name == ACCURACY_METRIC_NAME:
        acc = replace(final, name="acc")

    if protocol.measure_forward_transfer:
        fwt = forward_transfer(
            protocol.task_names,
            direction,
            store.pre_task_scores(),
            store.baseline_scores(),
        )
    else:
        fwt = _unavailable(
            "forward_transfer",
            "forward transfer was not measured (measure_forward_transfer is False)",
            SPACE_NORMALIZED,
        )

    return BenchmarkMetrics(
        metric_name=protocol.metric_name,
        metric_direction=direction,
        per_task_forgetting=per_task_forgetting(matrix, direction),
        average_forgetting=average_forgetting(matrix, direction),
        final_average_performance=final,
        backward_transfer=backward_transfer(matrix, direction),
        forward_transfer=fwt,
        acc=acc,
    )
