"""Task sequence and protocol configuration for the forgetting benchmark.

A benchmark run trains tasks in a fixed order T1 -> T2 -> ... -> TN. This module
describes *what* a run is (which tasks, in which order, scored by which metric,
with which optimizer-state policy) and *when* evaluation happens. It does not
train or evaluate anything.

Stage numbers are 1-based so they match the Task 1 notation: after stage i the
model has been trained through task Ti, and A(i, j) is its score on task Tj.

Example:
    protocol = BenchmarkProtocol(
        task_names=("A", "B", "C"),
        metric_name="accuracy",
        metric_direction=Direction.HIGHER_IS_BETTER,
    )
    protocol.tasks_evaluated_after(2)  # ("A", "B")
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Tuple

OPTIMIZER_RESET_EACH_TASK = "reset_each_task"
OPTIMIZER_CARRY_ACROSS_TASKS = "carry_across_tasks"
SUPPORTED_OPTIMIZER_POLICIES = (OPTIMIZER_RESET_EACH_TASK,)


class Direction(str, Enum):
    """Whether a larger metric value means a better model."""

    HIGHER_IS_BETTER = "higher_is_better"  # accuracy, F1
    LOWER_IS_BETTER = "lower_is_better"  # perplexity, loss, RMSE

    @property
    def sign(self) -> int:
        """+1 for higher-is-better, -1 for lower-is-better.

        Multiplying a raw score by this sign turns every metric into
        "higher is better", which is how the Task 1 formulas are written.
        """
        return 1 if self is Direction.HIGHER_IS_BETTER else -1


def validate_task_names(task_names: object) -> None:
    """Check that task names are a non-empty tuple of unique, clean strings.

    Shared by every class that holds task names, so the rules cannot drift.
    """
    if not isinstance(task_names, tuple):
        raise TypeError(
            "task_names must be a tuple of strings, e.g. ('A', 'B', 'C'); "
            f"got {type(task_names).__name__}."
        )
    if len(task_names) == 0:
        raise ValueError("A benchmark needs at least one task.")
    for name in task_names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Task names must be non-empty strings, got {name!r}.")
        if name != name.strip():
            raise ValueError(f"Task name {name!r} has leading or trailing whitespace.")
    duplicates = sorted({name for name in task_names if task_names.count(name) > 1})
    if duplicates:
        raise ValueError(f"Task names must be unique; duplicated: {duplicates}.")


@dataclass(frozen=True)
class BenchmarkProtocol:
    """Immutable description of one sequential-learning benchmark.

    Attributes:
        task_names: Task names in training order (T1 first). Must be a tuple of
            unique, non-empty strings.
        metric_name: Name of the performance metric, e.g. "accuracy".
        metric_direction: Whether higher or lower values are better.
        measure_forward_transfer: If True, the schedule also asks for the
            initial-model baseline B(j) and for each future task to be scored
            right before it is trained, which FWT needs.
        optimizer_state_policy: What happens to optimizer state between tasks.
            Only "reset_each_task" is supported.
    """

    task_names: Tuple[str, ...]
    metric_name: str
    metric_direction: Direction
    measure_forward_transfer: bool = False
    optimizer_state_policy: str = OPTIMIZER_RESET_EACH_TASK

    def __post_init__(self) -> None:
        self._validate_tasks()
        self._validate_metric()
        self._validate_forward_transfer_flag()
        self._validate_optimizer_policy()

    def _validate_tasks(self) -> None:
        validate_task_names(self.task_names)

    def _validate_metric(self) -> None:
        if not isinstance(self.metric_name, str) or not self.metric_name.strip():
            raise ValueError(
                f"metric_name must be a non-empty string, got {self.metric_name!r}."
            )
        if self.metric_name != self.metric_name.strip():
            raise ValueError(
                f"metric_name {self.metric_name!r} has leading or trailing whitespace."
            )
        if not isinstance(self.metric_direction, Direction):
            raise TypeError(
                "metric_direction must be a Direction, e.g. "
                "Direction.HIGHER_IS_BETTER; "
                f"got {self.metric_direction!r}."
            )

    def _validate_forward_transfer_flag(self) -> None:
        # Strings such as "false" are truthy, so a non-bool would silently
        # switch forward-transfer measurement on.
        if not isinstance(self.measure_forward_transfer, bool):
            raise TypeError(
                "measure_forward_transfer must be True or False, got "
                f"{self.measure_forward_transfer!r} "
                f"({type(self.measure_forward_transfer).__name__})."
            )

    def _validate_optimizer_policy(self) -> None:
        policy = self.optimizer_state_policy
        if policy == OPTIMIZER_CARRY_ACROSS_TASKS:
            raise ValueError(
                "optimizer_state_policy='carry_across_tasks' is not supported: "
                "train_autoregressive creates a fresh optimizer state on every "
                "call and does not return it. Use 'reset_each_task'."
            )
        if policy not in SUPPORTED_OPTIMIZER_POLICIES:
            raise ValueError(
                f"Unknown optimizer_state_policy {policy!r}; "
                f"supported: {list(SUPPORTED_OPTIMIZER_POLICIES)}."
            )

    @property
    def num_tasks(self) -> int:
        """Number of tasks N."""
        return len(self.task_names)

    def tasks_evaluated_after(self, stage: int) -> Tuple[str, ...]:
        """Tasks scored once training through Ti is finished: T1 ... Ti.

        These are the cells A(i, 1) ... A(i, i) of the performance matrix, so
        the matrix is lower-triangular.
        """
        self._check_stage(stage)
        return self.task_names[:stage]

    def tasks_evaluated_before(self, stage: int) -> Tuple[str, ...]:
        """Future task scored right before training Ti, for FWT.

        With forward-transfer measurement on, this is (Ti,) for i >= 2: the
        score A(i-1, i) of the model that has seen T1 ... T(i-1) but not Ti.
        Otherwise it is empty. T1 has no earlier training, so it never appears.
        """
        self._check_stage(stage)
        if self.measure_forward_transfer and stage >= 2:
            return (self.task_names[stage - 1],)
        return ()

    @property
    def baseline_tasks(self) -> Tuple[str, ...]:
        """Tasks scored by the initial model, before any training, as B(j).

        FWT compares against B(j) for j = 2 ... N, so T1 is not needed. Empty
        unless forward-transfer measurement is on.
        """
        return self.task_names[1:] if self.measure_forward_transfer else ()

    def to_dict(self) -> Dict[str, Any]:
        """JSON-friendly summary, recorded as experiment metadata."""
        return {
            "task_names": list(self.task_names),
            "num_tasks": self.num_tasks,
            "metric_name": self.metric_name,
            "metric_direction": self.metric_direction.value,
            "measure_forward_transfer": self.measure_forward_transfer,
            "optimizer_state_policy": self.optimizer_state_policy,
        }

    def _check_stage(self, stage: int) -> None:
        # bool is a subclass of int, so True would otherwise act like stage 1.
        if isinstance(stage, bool) or not isinstance(stage, int):
            raise TypeError(
                f"stage must be an int, got {stage!r} ({type(stage).__name__})."
            )
        if not 1 <= stage <= self.num_tasks:
            raise ValueError(
                f"stage must be between 1 and {self.num_tasks}, got {stage}."
            )
