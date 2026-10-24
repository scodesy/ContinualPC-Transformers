"""Command-line entry point for the forgetting benchmark.

Two small commands::

    python -m fabricpc.experiments.forgetting_benchmark demo [--out DIR] [--overwrite]
    python -m fabricpc.experiments.forgetting_benchmark show PATH/result.json

``demo`` runs the Task 1 worked example with a table of scores instead of a
model, prints the summary and, with ``--out``, exports JSON and CSV files.
``show`` loads a saved ``result.json`` (verifying it against its observations)
and prints the same summary. The real FabricPC example is a separate script.
"""

from __future__ import annotations

import argparse
import sys
from typing import Optional, Sequence

from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)
from fabricpc.experiments.forgetting_benchmark.reporting import (
    BenchmarkResult,
    export_result,
    format_summary,
    load_result,
)
from fabricpc.experiments.forgetting_benchmark.runner import run_benchmark

PROG = "python -m fabricpc.experiments.forgetting_benchmark"

# The Task 1 worked example, keyed by (number of tasks trained, task scored).
# State 0 is the initial model, so (0, task) is the baseline B(j) and
# (j - 1, Tj) is the pre-training score A(j - 1, j).
# B(2) = 0.40 and A(1, 2) = 0.45 are from the document; B(3) = 0.35 and
# A(2, 3) = 0.42 are illustrative values added so FWT covers every future task.
DEMO_SCORES = {
    (0, "B"): 0.40,
    (0, "C"): 0.35,
    (1, "A"): 0.80,
    (1, "B"): 0.45,
    (2, "A"): 0.75,
    (2, "B"): 0.85,
    (2, "C"): 0.42,
    (3, "A"): 0.60,
    (3, "B"): 0.78,
    (3, "C"): 0.90,
}


def build_demo_result() -> BenchmarkResult:
    """Run the Task 1 example through the real runner with fake train/eval."""
    protocol = BenchmarkProtocol(
        task_names=("A", "B", "C"),
        metric_name="accuracy",
        metric_direction=Direction.HIGHER_IS_BETTER,
        measure_forward_transfer=True,
    )
    run = run_benchmark(
        protocol,
        # The "model" is just how many tasks it has been trained on.
        train_fn=lambda state, task, stage: stage,
        eval_fn=lambda state, task: DEMO_SCORES[(state, task)],
        initial_state=0,
        metadata={
            "demo": True,
            "source": "Task 1 worked example; B(3) and A(2, 3) are illustrative",
        },
    )
    return BenchmarkResult.from_run(run)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=PROG, description="Continual-learning forgetting benchmark."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    demo = commands.add_parser(
        "demo", help="run the Task 1 worked example (no model) and print the summary"
    )
    demo.add_argument("--out", metavar="DIR", help="also export JSON and CSV here")
    demo.add_argument(
        "--overwrite", action="store_true", help="replace existing files in --out"
    )

    show = commands.add_parser("show", help="print the summary of a saved result.json")
    show.add_argument("path", metavar="PATH", help="a result.json written by export")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command line; returns the process exit code (0 on success)."""
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            result = build_demo_result()
            # Export first: a refused export (existing files) prints no summary.
            paths = (
                export_result(result, args.out, overwrite=args.overwrite)
                if args.out
                else None
            )
            print(format_summary(result), end="")
            if paths:
                print("\nWrote:")
                for path in paths.values():
                    print(f"  {path}")
        else:
            print(format_summary(load_result(args.path)), end="")
    except (OSError, ValueError, TypeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
