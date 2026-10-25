"""End-to-end test: the forgetting benchmark with real FabricPC training.

This runs ``examples/forgetting_benchmark_demo.py`` for real: a small predictive-
coding transformer is trained on two synthetic tasks in order, with the real
``train_autoregressive`` and ``evaluate_autoregressive``. Most checks are
structural (schedule, matrix shape, metrics agree with the matrix, exports
round-trip). Two checks look at behavior with wide margins, because learning
and forgetting are what the benchmark exists to show:

* the model learns the first task well above chance, and
* training on the second task makes it forget the first.

The tasks give conflicting answers to the same input token, so the second
effect is large (the example run drops from about 0.7 to about 0.3).
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from fabricpc.experiments.forgetting_benchmark import (
    BenchmarkResult,
    Phase,
    export_result,
    format_summary,
    load_result,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_PATH = REPO_ROOT / "examples" / "forgetting_benchmark_demo.py"

CHANCE = 1 / 8  # vocabulary of 8 tokens
SHORT_RUN = dict(num_tasks=2, num_epochs=1.0, measure_forward_transfer=False)


@pytest.fixture(scope="module")
def demo():
    """The example script, loaded by path (``examples`` is not a package to import).

    The script imports ``jax_setup`` from the repository root, so the root is put
    on ``sys.path`` while it loads.
    """
    spec = importlib.util.spec_from_file_location("cl_forgetting_demo", EXAMPLE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(REPO_ROOT))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(REPO_ROOT))
    return module


@pytest.fixture(scope="module")
def result(demo) -> BenchmarkResult:
    """One real two-task run, shared by the tests below (about 20 to 30 s on CPU)."""
    return demo.run_demo(num_tasks=2, num_epochs=30.0, measure_forward_transfer=True)


def metric(result, name, task=None):
    return next(
        m
        for m in result.metrics.all_results()
        if m.name == name and m.task_name == task
    )


# ---------------------------------------------------------------------------
# The real run
# ---------------------------------------------------------------------------


class TestRealRun:
    def test_tasks_run_in_declared_order(self, result):
        assert result.protocol.task_names == ("step1", "step2")

    def test_matrix_is_lower_triangular_with_missing_cells_kept_missing(self, result):
        rows = result.store.performance_matrix().rows
        assert rows[0][1] is None
        assert rows[0][0] is not None
        assert rows[1][0] is not None and rows[1][1] is not None

    def test_every_score_is_a_valid_accuracy(self, result):
        for o in result.store.observations:
            assert np.isfinite(o.value)
            assert 0.0 <= o.value <= 1.0

    def test_schedule_with_forward_transfer(self, result):
        by_phase = {}
        for o in result.store.observations:
            by_phase.setdefault(o.phase, []).append((o.stage, o.task_name))
        # Initial model scored on the future task, before any training.
        assert by_phase[Phase.BASELINE] == [(0, "step2")]
        # step2 scored right before it was trained.
        assert by_phase[Phase.PRE_TASK] == [(1, "step2")]
        # After stage i, tasks 1..i are scored: 1 + 2 cells.
        assert sorted(by_phase[Phase.POST_TASK]) == [
            (1, "step1"),
            (2, "step1"),
            (2, "step2"),
        ]

    def test_metrics_agree_with_the_matrix(self, result):
        matrix = result.store.performance_matrix()
        a11, a21, a22 = matrix.get(1, 1), matrix.get(2, 1), matrix.get(2, 2)
        assert metric(result, "forgetting", "step1").value == pytest.approx(a11 - a21)
        assert metric(result, "backward_transfer").value == pytest.approx(a21 - a11)
        assert metric(result, "average_forgetting").value == pytest.approx(a11 - a21)
        assert metric(result, "acc").value == pytest.approx((a21 + a22) / 2)
        pre = result.store.pre_task_scores()["step2"]
        base = result.store.baseline_scores()["step2"]
        assert metric(result, "forward_transfer").value == pytest.approx(pre - base)

    def test_the_first_task_is_learned_well_above_chance(self, result):
        assert result.store.performance_matrix().get(1, 1) > 2 * CHANCE

    def test_learning_the_second_task_causes_forgetting_of_the_first(self, result):
        assert metric(result, "forgetting", "step1").value > 0.1
        assert metric(result, "backward_transfer").value < -0.1

    def test_the_run_metadata_records_how_to_reproduce_it(self, result):
        meta = result.metadata
        assert meta["seed"] == 0
        assert "random initialization" in meta["model_init"]
        assert meta["optimizer"]["name"] == "adamw"
        assert meta["optimizer"]["learning_rate"] == pytest.approx(3e-3)
        assert meta["training"]["num_epochs_per_task"] == 30.0
        assert meta["data"]["eval_sequences"] == 64
        assert meta["adapter"]["adapter"] == "autoregressive"
        assert result.protocol.optimizer_state_policy == "reset_each_task"

    def test_summary_prints_the_matrix_and_every_metric(self, result):
        text = format_summary(result)
        assert "step1 -> step2" in text
        for name in ("average_forgetting", "backward_transfer", "forward_transfer"):
            assert name in text

    def test_export_and_load_round_trip(self, result, tmp_path):
        paths = export_result(result, tmp_path / "run")
        assert sorted(p.name for p in paths.values()) == [
            "metrics.csv",
            "observations.csv",
            "performance_matrix_accuracy.csv",
            "result.json",
        ]
        loaded = load_result(paths["result_json"])
        assert loaded.to_dict() == result.to_dict()
        data = json.loads(paths["result_json"].read_text())
        assert data["derived"]["performance_matrix"]["rows"][0][1] is None


# ---------------------------------------------------------------------------
# Short real runs (one epoch per task: fast, but still real FabricPC training)
# ---------------------------------------------------------------------------


class TestShortRuns:
    def test_same_seed_gives_the_same_matrix(self, demo):
        first = demo.run_demo(**SHORT_RUN)
        second = demo.run_demo(**SHORT_RUN)
        assert first.store.performance_matrix() == second.store.performance_matrix()

    def test_command_line_runs_and_exports(self, demo, tmp_path, capsys):
        out = tmp_path / "cli_run"
        demo.main(
            [
                "--num_tasks",
                "2",
                "--num_epochs",
                "1",
                "--no_forward_transfer",
                "--out",
                str(out),
            ]
        )
        printed = capsys.readouterr().out
        assert "Forgetting benchmark - metric: accuracy" in printed
        assert "Wrote:" in printed
        loaded = load_result(out / "result.json")
        assert loaded.protocol.measure_forward_transfer is False
        assert metric(loaded, "forward_transfer").available is False


# ---------------------------------------------------------------------------
# The example's data helpers (no training)
# ---------------------------------------------------------------------------


class TestExampleData:
    def test_targets_are_the_inputs_shifted_by_one(self, demo):
        x, y = demo.make_sequences(1, 16, 8, 12, np.random.default_rng(0))
        assert x.shape == y.shape == (16, 12)
        np.testing.assert_array_equal(x[:, 1:], y[:, :-1])

    def test_about_ten_percent_of_tokens_break_the_rule(self, demo):
        x, y = demo.make_sequences(2, 2000, 8, 16, np.random.default_rng(0))
        broken = np.mean(y != (x + 2) % 8)
        # 10% are replaced by a random token, and 1/8 of those still match.
        assert 0.06 < broken < 0.10

    def test_task_data_is_reproducible_and_train_differs_from_eval(self, demo):
        make = lambda: demo.make_task_data(1, 0, 0, 8, 16, 32, 64, 32)
        a, b = make(), make()
        batch_a = next(iter(a.eval_loader))
        batch_b = next(iter(b.eval_loader))
        np.testing.assert_array_equal(batch_a["x"], batch_b["x"])
        assert not np.array_equal(
            next(iter(a.train_loader))["x"], next(iter(a.eval_loader))["x"]
        )

    def test_different_seed_gives_different_data(self, demo):
        seed0 = demo.make_task_data(1, 0, 0, 8, 16, 32, 64, 32)
        seed1 = demo.make_task_data(1, 0, 1, 8, 16, 32, 64, 32)
        assert not np.array_equal(
            next(iter(seed0.eval_loader))["x"], next(iter(seed1.eval_loader))["x"]
        )

    def test_different_tasks_get_different_data(self, demo):
        one = demo.make_task_data(1, 0, 0, 8, 16, 32, 64, 32)
        two = demo.make_task_data(2, 1, 0, 8, 16, 32, 64, 32)
        assert not np.array_equal(
            next(iter(one.eval_loader))["y"], next(iter(two.eval_loader))["y"]
        )

    def test_the_evaluation_loader_declares_it_does_not_shuffle(self, demo):
        data = demo.make_task_data(1, 0, 0, 8, 16, 32, 64, 32)
        assert data.eval_loader.shuffle is False
        first = [b["x"].copy() for b in data.eval_loader]
        second = [b["x"].copy() for b in data.eval_loader]
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_loader_batches_are_integer_token_ids(self, demo):
        data = demo.make_task_data(1, 0, 0, 8, 16, 32, 64, 32)
        batch = next(iter(data.train_loader))
        assert set(batch) == {"x", "y"}
        assert batch["x"].shape == (32, 16) and batch["x"].dtype == np.int32
        assert batch["y"].dtype == np.int32

    def test_loader_rejects_fewer_sequences_than_one_batch(self, demo):
        x = np.zeros((4, 8), dtype=np.int32)
        with pytest.raises(ValueError, match="fewer than one batch"):
            demo.ArrayLoader(x, x, batch_size=32)

    def test_loader_rejects_mismatched_arrays(self, demo):
        with pytest.raises(ValueError, match="same number"):
            demo.ArrayLoader(
                np.zeros((8, 4), np.int32), np.zeros((9, 4), np.int32), batch_size=4
            )

    @pytest.mark.parametrize("num_tasks", [0, 1, 8, 20])
    def test_run_demo_rejects_an_unusable_number_of_tasks(self, demo, num_tasks):
        with pytest.raises(ValueError, match="num_tasks"):
            demo.run_demo(num_tasks=num_tasks)
