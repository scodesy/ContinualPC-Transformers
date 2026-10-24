"""Continual-learning forgetting benchmark for FabricPC.

Implements the Task 1 protocol: sequential training T1 -> ... -> TN, a
stage-by-task performance matrix A(i, j), and forgetting, ACC, BWT and FWT
metrics.

Typical use::

    protocol = BenchmarkProtocol(("A", "B"), "accuracy", Direction.HIGHER_IS_BETTER)
    run = run_benchmark(protocol, train_fn, eval_fn, initial_state)
    result = BenchmarkResult.from_run(run)
    print(format_summary(result))
    export_result(result, "results/my_run")

The FabricPC training adapter lives in ``adapters`` and is imported from there
(``from fabricpc.experiments.forgetting_benchmark.adapters import ...``).
"""

from fabricpc.experiments.forgetting_benchmark.metrics import (
    BenchmarkMetrics,
    MetricResult,
    Status,
    average_forgetting,
    backward_transfer,
    compute_metrics,
    final_average_performance,
    forward_transfer,
    per_task_forgetting,
)
from fabricpc.experiments.forgetting_benchmark.observations import (
    Observation,
    ObservationStore,
    PerformanceMatrix,
    Phase,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)
from fabricpc.experiments.forgetting_benchmark.reporting import (
    BenchmarkResult,
    export_result,
    format_summary,
    load_result,
    result_to_json,
)
from fabricpc.experiments.forgetting_benchmark.runner import (
    BenchmarkRun,
    BenchmarkRunError,
    run_benchmark,
)

__all__ = [
    "BenchmarkMetrics",
    "BenchmarkProtocol",
    "BenchmarkResult",
    "BenchmarkRun",
    "BenchmarkRunError",
    "Direction",
    "MetricResult",
    "Observation",
    "ObservationStore",
    "PerformanceMatrix",
    "Phase",
    "Status",
    "average_forgetting",
    "backward_transfer",
    "compute_metrics",
    "export_result",
    "final_average_performance",
    "format_summary",
    "forward_transfer",
    "load_result",
    "per_task_forgetting",
    "result_to_json",
    "run_benchmark",
]
