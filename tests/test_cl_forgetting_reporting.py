"""Tests for the canonical result, JSON/CSV export, loading and console summary.

A fake train/evaluate pair reads scores from a table, so every number is known in
advance and no model is involved. The golden-file test at the end fails whenever
the JSON schema changes, even by accident.
"""

import copy
import csv
import io
import json
import os
from pathlib import Path

import pytest

from fabricpc.experiments.forgetting_benchmark import metrics as metrics_module
from fabricpc.experiments.forgetting_benchmark import reporting
from fabricpc.experiments.forgetting_benchmark.metrics import (
    Status,
    compute_metrics,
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
    render_metrics_csv,
    render_observations_csv,
    render_performance_matrix_csv,
    result_to_json,
)
from fabricpc.experiments.forgetting_benchmark.runner import run_benchmark

HIGHER = Direction.HIGHER_IS_BETTER
LOWER = Direction.LOWER_IS_BETTER
NAMES3 = ("A", "B", "C")

# The Task 1 worked example, keyed by (number of tasks trained, task scored).
# State 0 is the initial model; a task index above the state is a pre-task score.
TASK1_SCORES = {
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

# Perplexity (lower is better), no forward transfer.
PERPLEXITY_SCORES = {
    (1, "A"): 10.0,
    (2, "A"): 12.0,
    (2, "B"): 8.0,
    (3, "A"): 15.0,
    (3, "B"): 9.0,
    (3, "C"): 7.0,
}

GOLDEN_PATH = Path(__file__).parent / "data" / "cl_forgetting_golden_result.json"


def make_run(
    scores=TASK1_SCORES,
    names=NAMES3,
    direction=HIGHER,
    metric="accuracy",
    forward_transfer=True,
    metadata=None,
):
    protocol = BenchmarkProtocol(
        task_names=names,
        metric_name=metric,
        metric_direction=direction,
        measure_forward_transfer=forward_transfer,
    )
    return run_benchmark(
        protocol,
        lambda state, task, stage: stage,
        lambda state, task: scores[(state, task)],
        0,
        metadata,
    )


def make_result(**kwargs):
    return BenchmarkResult.from_run(make_run(**kwargs))


def parse_csv(text):
    return list(csv.reader(io.StringIO(text)))


def metric_by_key(result, name, task=None):
    for m in result.metrics.all_results():
        if m.name == name and m.task_name == task:
            return m
    raise AssertionError(f"no metric {name!r} for task {task!r}")


# ---------------------------------------------------------------------------
# The result object
# ---------------------------------------------------------------------------


class TestBenchmarkResult:
    def test_from_run_carries_the_stores_metrics_and_metadata(self):
        run = make_run(metadata={"seed": 7})
        result = BenchmarkResult.from_run(run)
        assert result.store is run.store
        assert result.metrics is run.metrics
        assert result.metadata == {"seed": 7}
        assert result.protocol is run.store.protocol

    def test_from_store_computes_the_metrics(self):
        store = make_run().store
        result = BenchmarkResult.from_store(store, {"seed": 1})
        assert result.metrics == compute_metrics(store)

    def test_known_values_of_the_task1_example(self):
        result = make_result()
        assert metric_by_key(result, "acc").value == pytest.approx(0.76)
        assert metric_by_key(result, "backward_transfer").value == pytest.approx(-0.135)
        assert metric_by_key(result, "forgetting", "A").value == pytest.approx(0.20)
        assert metric_by_key(result, "forgetting", "B").value == pytest.approx(0.07)
        assert metric_by_key(result, "average_forgetting").value == pytest.approx(0.135)
        assert metric_by_key(result, "forward_transfer").value == pytest.approx(0.06)

    def test_metadata_is_copied_so_later_changes_do_not_leak_in(self):
        metadata = {"train": {"epochs": 1}}
        result = BenchmarkResult.from_run(make_run(metadata=metadata))
        metadata["train"]["epochs"] = 99
        assert result.metadata == {"train": {"epochs": 1}}

    def test_to_dict_does_not_expose_the_internal_metadata(self):
        result = make_result(metadata={"train": {"epochs": 1}})
        result.to_dict()["metadata"]["train"]["epochs"] = 99
        assert result.metadata == {"train": {"epochs": 1}}

    def test_no_metadata_means_empty_dict(self):
        assert make_result().metadata == {}

    def test_metrics_that_disagree_with_the_store_are_rejected(self):
        run = make_run()
        other = make_run(scores={**TASK1_SCORES, (3, "A"): 0.10})
        with pytest.raises(ValueError, match="do not match the observations"):
            BenchmarkResult(run.store, other.metrics, {})

    def test_invalid_metadata_is_rejected(self):
        run = make_run()
        with pytest.raises(TypeError):
            BenchmarkResult(run.store, run.metrics, {"bad": object()})

    def test_non_dict_metadata_is_rejected(self):
        run = make_run()
        with pytest.raises(TypeError, match="metadata must be a dict"):
            BenchmarkResult(run.store, run.metrics, [1, 2])

    def test_wrong_argument_types(self):
        run = make_run()
        with pytest.raises(TypeError):
            BenchmarkResult("store", run.metrics, {})
        with pytest.raises(TypeError):
            BenchmarkResult(run.store, "metrics", {})
        with pytest.raises(TypeError):
            BenchmarkResult.from_store("store")
        with pytest.raises(TypeError):
            BenchmarkResult.from_run("run")

    def test_the_result_is_immutable(self):
        result = make_result()
        with pytest.raises(AttributeError):
            result.metadata = {}


# ---------------------------------------------------------------------------
# to_dict / from_dict
# ---------------------------------------------------------------------------


class TestDictForm:
    def test_top_level_keys_and_versions(self):
        data = make_result().to_dict()
        assert set(data) == {
            "schema_version",
            "observation_schema_version",
            "protocol",
            "metadata",
            "observations",
            "derived",
        }
        assert data["schema_version"] == 1
        assert data["observation_schema_version"] == 1
        assert set(data["derived"]) == {
            "performance_matrix",
            "baseline_scores",
            "pre_task_scores",
            "metrics",
        }

    def test_matrix_orientation_and_missing_cells_are_null(self):
        matrix = make_result().to_dict()["derived"]["performance_matrix"]
        assert matrix["task_names"] == ["A", "B", "C"]
        assert matrix["rows"] == [
            [0.80, None, None],
            [0.75, 0.85, None],
            [0.60, 0.78, 0.90],
        ]

    def test_baseline_and_pre_task_scores_stay_separate_from_the_matrix(self):
        derived = make_result().to_dict()["derived"]
        assert derived["baseline_scores"] == {"B": 0.40, "C": 0.35}
        assert derived["pre_task_scores"] == {"B": 0.45, "C": 0.42}

    def test_without_forward_transfer_those_sections_are_empty(self):
        derived = make_result(forward_transfer=False).to_dict()["derived"]
        assert derived["baseline_scores"] == {}
        assert derived["pre_task_scores"] == {}

    def test_unavailable_metric_has_null_value_and_a_reason(self):
        metrics = make_result(forward_transfer=False).to_dict()["derived"]["metrics"]
        fwt = next(m for m in metrics["metrics"] if m["name"] == "forward_transfer")
        assert fwt["status"] == "unavailable"
        assert fwt["value"] is None
        assert "not measured" in fwt["reason"]

    def test_round_trip_through_a_dict(self):
        result = make_result(metadata={"seed": 3, "nested": {"a": [1, 2]}})
        rebuilt = BenchmarkResult.from_dict(result.to_dict())
        assert rebuilt.to_dict() == result.to_dict()
        assert rebuilt.metrics == result.metrics

    def test_round_trip_through_json_text_is_exact(self):
        result = make_result(metadata={"seed": 3})
        rebuilt = BenchmarkResult.from_dict(json.loads(result_to_json(result)))
        assert rebuilt.to_dict() == result.to_dict()
        assert rebuilt.metrics == result.metrics

    def test_round_trip_for_lower_is_better_metric(self):
        result = make_result(
            scores=PERPLEXITY_SCORES,
            direction=LOWER,
            metric="perplexity",
            forward_transfer=False,
        )
        rebuilt = BenchmarkResult.from_dict(json.loads(result_to_json(result)))
        assert rebuilt.protocol.metric_direction is LOWER
        assert rebuilt.to_dict() == result.to_dict()

    def test_round_trip_for_a_single_task(self):
        result = make_result(
            scores={(1, "A"): 0.5}, names=("A",), forward_transfer=False
        )
        rebuilt = BenchmarkResult.from_dict(json.loads(result_to_json(result)))
        assert rebuilt.to_dict() == result.to_dict()
        assert metric_by_key(rebuilt, "backward_transfer").status is Status.UNAVAILABLE


class TestTamperDetection:
    """A saved file is never trusted: derived values must match the observations."""

    def data(self):
        return make_result().to_dict()

    def test_edited_metric_value_is_rejected(self):
        data = self.data()
        data["derived"]["metrics"]["metrics"][0]["value"] += 0.01
        with pytest.raises(ValueError, match="'metrics' does not match"):
            BenchmarkResult.from_dict(data)

    def test_edited_matrix_cell_is_rejected(self):
        data = self.data()
        data["derived"]["performance_matrix"]["rows"][2][0] = 0.99
        with pytest.raises(ValueError, match="'performance_matrix' does not match"):
            BenchmarkResult.from_dict(data)

    def test_missing_cell_filled_with_zero_is_rejected(self):
        data = self.data()
        data["derived"]["performance_matrix"]["rows"][0][1] = 0.0
        with pytest.raises(ValueError, match="'performance_matrix' does not match"):
            BenchmarkResult.from_dict(data)

    def test_edited_baseline_is_rejected(self):
        data = self.data()
        data["derived"]["baseline_scores"]["B"] = 0.0
        with pytest.raises(ValueError, match="'baseline_scores' does not match"):
            BenchmarkResult.from_dict(data)

    def test_edited_observation_is_caught_by_the_derived_check(self):
        data = self.data()
        data["observations"][0]["value"] = 0.123
        with pytest.raises(ValueError, match="does not match"):
            BenchmarkResult.from_dict(data)

    def test_int_where_float_was_written_is_rejected(self):
        data = self.data()
        data["derived"]["performance_matrix"]["rows"][0][0] = 1
        data["observations"][0]["value"] = 0.80
        with pytest.raises(ValueError, match="does not match"):
            BenchmarkResult.from_dict(data)

    def test_missing_derived_key(self):
        data = self.data()
        del data["derived"]["metrics"]
        with pytest.raises(ValueError, match="wrong keys"):
            BenchmarkResult.from_dict(data)

    def test_missing_and_unexpected_top_level_keys(self):
        data = self.data()
        del data["metadata"]
        with pytest.raises(ValueError, match="wrong keys"):
            BenchmarkResult.from_dict(data)
        data = self.data()
        data["extra"] = 1
        with pytest.raises(ValueError, match="wrong keys"):
            BenchmarkResult.from_dict(data)

    @pytest.mark.parametrize("version", [0, 2, "1", None, True, 1.5])
    def test_unknown_result_schema_version(self, version):
        data = self.data()
        data["schema_version"] = version
        with pytest.raises(ValueError, match="schema_version"):
            BenchmarkResult.from_dict(data)

    @pytest.mark.parametrize("version", [0, 2, "1", True])
    def test_unknown_observation_schema_version(self, version):
        data = self.data()
        data["observation_schema_version"] = version
        with pytest.raises(ValueError, match="observation_schema_version"):
            BenchmarkResult.from_dict(data)

    def test_unscheduled_observation_is_rejected(self):
        data = self.data()
        data["observations"].append(
            {"phase": "post_task", "stage": 1, "task_name": "C", "value": 0.5}
        )
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            BenchmarkResult.from_dict(data)

    def test_conflicting_duplicate_observation_is_rejected(self):
        data = self.data()
        duplicate = copy.deepcopy(data["observations"][0])
        duplicate["value"] = 0.5
        data["observations"].append(duplicate)
        with pytest.raises(ValueError, match="conflicting duplicate"):
            BenchmarkResult.from_dict(data)

    def test_metadata_must_be_a_dict(self):
        data = self.data()
        data["metadata"] = ["seed"]
        with pytest.raises(TypeError, match="metadata must be a dict"):
            BenchmarkResult.from_dict(data)

    def test_non_dict_input(self):
        with pytest.raises(TypeError):
            BenchmarkResult.from_dict([1, 2, 3])


# ---------------------------------------------------------------------------
# JSON text
# ---------------------------------------------------------------------------


class TestJsonText:
    def test_is_valid_json_ending_in_a_newline(self):
        text = result_to_json(make_result())
        assert text.endswith("\n")
        assert json.loads(text)["schema_version"] == 1

    def test_matches_to_dict_exactly(self):
        result = make_result(metadata={"seed": 1})
        assert json.loads(result_to_json(result)) == result.to_dict()

    def test_missing_cells_are_null_not_zero(self):
        rows = json.loads(result_to_json(make_result()))["derived"][
            "performance_matrix"
        ]["rows"]
        assert rows[0][1] is None and rows[0][2] is None and rows[1][2] is None

    def test_output_is_deterministic(self):
        assert result_to_json(make_result()) == result_to_json(make_result())

    def test_rejects_non_results(self):
        with pytest.raises(TypeError):
            result_to_json({"not": "a result"})


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------


class TestObservationsCsv:
    def test_header_and_one_row_per_observation(self):
        result = make_result()
        rows = parse_csv(render_observations_csv(result))
        assert rows[0] == ["phase", "stage", "task_name", "value"]
        assert len(rows) - 1 == len(result.store)

    def test_rows_agree_with_the_store(self):
        result = make_result()
        rows = parse_csv(render_observations_csv(result))[1:]
        from_csv = [(r[0], int(r[1]), r[2], float(r[3])) for r in rows]
        from_store = [
            (o.phase.value, o.stage, o.task_name, o.value)
            for o in result.store.observations
        ]
        assert from_csv == from_store

    def test_every_phase_appears_when_forward_transfer_is_measured(self):
        rows = parse_csv(render_observations_csv(make_result()))[1:]
        assert {r[0] for r in rows} == {"baseline", "pre_task", "post_task"}

    def test_values_round_trip_exactly(self):
        result = make_result(scores={**TASK1_SCORES, (3, "C"): 0.1 + 0.2})
        rows = parse_csv(render_observations_csv(result))[1:]
        last = next(
            r for r in rows if r[0] == "post_task" and r[1] == "3" and r[2] == "C"
        )
        assert float(last[3]) == 0.1 + 0.2


class TestPerformanceMatrixCsv:
    def test_header_and_orientation(self):
        rows = parse_csv(render_performance_matrix_csv(make_result()))
        assert rows[0] == ["stage", "trained_through", "A", "B", "C"]
        assert rows[1][:2] == ["1", "A"]
        assert rows[3][:2] == ["3", "C"]

    def test_agrees_with_the_matrix(self):
        result = make_result()
        matrix = result.store.performance_matrix()
        rows = parse_csv(render_performance_matrix_csv(result))[1:]
        for i, row in enumerate(rows, start=1):
            for j, cell in enumerate(row[2:], start=1):
                expected = matrix.get(i, j)
                assert (cell == "") == (expected is None)
                if expected is not None:
                    assert float(cell) == expected

    def test_unmeasured_cells_are_blank_never_zero(self):
        rows = parse_csv(render_performance_matrix_csv(make_result()))
        assert rows[1][3:] == ["", ""]
        assert rows[2][4] == ""
        assert "0" not in [c for r in rows[1:] for c in r[2:] if c == "0"]

    def test_lower_is_better_values_stay_raw(self):
        result = make_result(
            scores=PERPLEXITY_SCORES,
            direction=LOWER,
            metric="perplexity",
            forward_transfer=False,
        )
        rows = parse_csv(render_performance_matrix_csv(result))
        assert rows[3][2:] == ["15.0", "9.0", "7.0"]

    def test_task_names_with_commas_are_quoted(self):
        result = make_result(
            scores={(1, "a,b"): 0.5, (2, "a,b"): 0.4, (2, "c"): 0.6},
            names=("a,b", "c"),
            forward_transfer=False,
        )
        rows = parse_csv(render_performance_matrix_csv(result))
        assert rows[0] == ["stage", "trained_through", "a,b", "c"]


class TestMetricsCsv:
    def test_header(self):
        rows = parse_csv(render_metrics_csv(make_result()))
        assert rows[0] == ["name", "task_name", "status", "value", "reason", "space"]

    def test_one_row_per_metric_in_the_result(self):
        result = make_result()
        rows = parse_csv(render_metrics_csv(result))[1:]
        assert len(rows) == len(result.metrics.all_results())

    def test_values_agree_with_the_result(self):
        result = make_result()
        rows = parse_csv(render_metrics_csv(result))[1:]
        for row, m in zip(rows, result.metrics.all_results()):
            name, task, status, value, reason, space = row
            assert name == m.name
            assert task == (m.task_name or "")
            assert status == m.status.value
            assert space == m.space
            assert float(value) == m.value
            assert reason == ""

    def test_unavailable_metric_has_blank_value_and_a_reason(self):
        result = make_result(forward_transfer=False)
        rows = parse_csv(render_metrics_csv(result))[1:]
        fwt = next(r for r in rows if r[0] == "forward_transfer")
        assert fwt[2] == "unavailable"
        assert fwt[3] == ""
        assert "not measured" in fwt[4]

    def test_reason_with_commas_survives_the_csv_round_trip(self):
        # N = 1: backward transfer is unavailable with a long reason.
        result = make_result(
            scores={(1, "A"): 0.5}, names=("A",), forward_transfer=False
        )
        rows = parse_csv(render_metrics_csv(result))[1:]
        bwt = next(r for r in rows if r[0] == "backward_transfer")
        assert bwt[4] == metric_by_key(result, "backward_transfer").reason

    def test_acc_row_exists_only_for_accuracy(self):
        names = [r[0] for r in parse_csv(render_metrics_csv(make_result()))[1:]]
        assert "acc" in names
        perplexity = make_result(
            scores=PERPLEXITY_SCORES,
            direction=LOWER,
            metric="perplexity",
            forward_transfer=False,
        )
        names = [r[0] for r in parse_csv(render_metrics_csv(perplexity))[1:]]
        assert "acc" not in names
        assert "final_average_performance" in names

    def test_lower_is_better_metrics_use_the_normalized_space(self):
        result = make_result(
            scores=PERPLEXITY_SCORES,
            direction=LOWER,
            metric="perplexity",
            forward_transfer=False,
        )
        rows = {(r[0], r[1]): r for r in parse_csv(render_metrics_csv(result))[1:]}
        # F(A) = max(-10, -12) - (-15) = 5: positive means degradation.
        assert float(rows[("forgetting", "A")][3]) == pytest.approx(5.0)
        assert rows[("forgetting", "A")][5] == "normalized"
        assert float(rows[("backward_transfer", "")][3]) == pytest.approx(-3.0)
        # The final average is a level, so it stays in raw perplexity units.
        final = rows[("final_average_performance", "")]
        assert float(final[3]) == pytest.approx(31 / 3)
        assert final[5] == "raw"

    @pytest.mark.parametrize(
        "render",
        [render_observations_csv, render_performance_matrix_csv, render_metrics_csv],
    )
    def test_renderers_reject_non_results(self, render):
        with pytest.raises(TypeError):
            render("not a result")


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------


class TestSummary:
    def test_shows_setup_matrix_and_metrics(self):
        text = format_summary(make_result())
        assert "metric: accuracy (higher is better)" in text
        assert "A -> B -> C" in text
        assert "Forward transfer: measured" in text
        assert "reset_each_task" in text
        assert "Performance matrix A(i, j)" in text
        assert "average_forgetting" in text
        assert "backward_transfer" in text
        assert "forward_transfer" in text
        assert "forgetting [A]" in text
        assert "forgetting [B]" in text
        assert "acc" in text

    def test_matrix_values_and_missing_marks(self):
        lines = format_summary(make_result()).splitlines()
        header = next(i for i, l in enumerate(lines) if l.startswith("trained through"))
        row_a, row_b, row_c = lines[header + 1 : header + 4]
        assert row_a.split() == ["A", "0.8000", "-", "-"]
        assert row_b.split() == ["B", "0.7500", "0.8500", "-"]
        assert row_c.split() == ["C", "0.6000", "0.7800", "0.9000"]

    def test_metric_values_match_the_result(self):
        result = make_result()
        text = format_summary(result)
        for m in result.metrics.all_results():
            label = m.name if m.task_name is None else f"{m.name} [{m.task_name}]"
            line = next(l for l in text.splitlines() if l.strip().startswith(label))
            assert line.split()[-1] == f"{m.value:.4f}"

    def test_unavailable_metric_shows_its_reason(self):
        text = format_summary(make_result(forward_transfer=False))
        line = next(
            l
            for l in text.splitlines()
            if "forward_transfer" in l and "unavailable" in l
        )
        assert "not measured" in line
        assert "Forward transfer: not measured" in text

    def test_lower_is_better_adds_a_note(self):
        result = make_result(
            scores=PERPLEXITY_SCORES,
            direction=LOWER,
            metric="perplexity",
            forward_transfer=False,
        )
        text = format_summary(result)
        assert "perplexity (lower is better)" in text
        assert "multiplied by -1" in text
        assert "multiplied by -1" not in format_summary(make_result())

    def test_metadata_is_listed_and_long_values_are_truncated(self):
        result = make_result(metadata={"seed": 7, "long": "x" * 500})
        text = format_summary(result)
        assert "seed: 7" in text
        long_line = next(l for l in text.splitlines() if l.strip().startswith("long:"))
        assert long_line.endswith("...")
        assert len(long_line) < 120

    def test_no_metadata_section_when_empty(self):
        assert "Metadata" not in format_summary(make_result())

    def test_ends_with_a_single_newline(self):
        text = format_summary(make_result())
        assert text.endswith("\n") and not text.endswith("\n\n")

    def test_rejects_non_results(self):
        with pytest.raises(TypeError):
            format_summary(None)


class TestNoMetricFormulaOutsideTheResult:
    """Exports and the summary only read the result; they never recompute."""

    def test_summary_and_renderers_work_with_every_formula_disabled(self, monkeypatch):
        result = make_result(metadata={"seed": 1})

        def boom(*args, **kwargs):
            raise AssertionError("a metric formula was called by an output")

        for name in (
            "per_task_forgetting",
            "average_forgetting",
            "final_average_performance",
            "backward_transfer",
            "forward_transfer",
            "compute_metrics",
        ):
            monkeypatch.setattr(metrics_module, name, boom)
        monkeypatch.setattr(reporting, "compute_metrics", boom)

        assert "average_forgetting" in format_summary(result)
        assert "average_forgetting" in render_metrics_csv(result)
        assert render_observations_csv(result)
        assert render_performance_matrix_csv(result)
        assert json.loads(result_to_json(result))["derived"]["metrics"]["metrics"]

    def test_all_outputs_show_the_same_numbers(self):
        result = make_result()
        csv_values = {
            (r[0], r[1]): float(r[3]) for r in parse_csv(render_metrics_csv(result))[1:]
        }
        json_values = {
            (m["name"], m["task_name"] or ""): m["value"]
            for m in json.loads(result_to_json(result))["derived"]["metrics"]["metrics"]
        }
        object_values = {
            (m.name, m.task_name or ""): m.value for m in result.metrics.all_results()
        }
        assert csv_values == json_values == object_values


# ---------------------------------------------------------------------------
# File names and writing
# ---------------------------------------------------------------------------


class TestFileStem:
    @pytest.mark.parametrize(
        "name, expected",
        [
            ("accuracy", "accuracy"),
            ("val/acc", "val_acc"),
            ("val acc", "val_acc"),
            ("a//b\\c", "a_b_c"),
            ("../evil", "evil"),
            ("loss@1", "loss_1"),
            ("top-1.acc", "top-1.acc"),
            ("...", "metric"),
            ("%%%", "metric"),
        ],
    )
    def test_safe_stem(self, name, expected):
        assert reporting._safe_file_stem(name) == expected


class TestExport:
    def test_writes_the_four_files(self, tmp_path):
        paths = export_result(make_result(), tmp_path / "out")
        assert set(paths) == {
            "observations_csv",
            "performance_matrix_csv",
            "metrics_csv",
            "result_json",
        }
        assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
            "metrics.csv",
            "observations.csv",
            "performance_matrix_accuracy.csv",
            "result.json",
        ]
        assert all(p.is_file() for p in paths.values())

    def test_file_contents_equal_the_rendered_text(self, tmp_path):
        result = make_result(metadata={"seed": 1})
        paths = export_result(result, tmp_path)
        assert paths["result_json"].read_text() == result_to_json(result)
        assert paths["observations_csv"].read_text() == render_observations_csv(result)
        assert paths["performance_matrix_csv"].read_text() == (
            render_performance_matrix_csv(result)
        )
        assert paths["metrics_csv"].read_text() == render_metrics_csv(result)

    def test_metric_name_is_sanitized_in_the_file_name(self, tmp_path):
        result = make_result(metric="val/acc")
        paths = export_result(result, tmp_path)
        assert paths["performance_matrix_csv"].name == "performance_matrix_val_acc.csv"
        assert not (tmp_path / "val").exists()

    def test_creates_nested_directories(self, tmp_path):
        target = tmp_path / "a" / "b" / "c"
        export_result(make_result(), target)
        assert (target / "result.json").is_file()

    def test_accepts_str_paths(self, tmp_path):
        export_result(make_result(), str(tmp_path / "out"))
        assert (tmp_path / "out" / "result.json").is_file()

    def test_export_then_load_gives_the_same_result(self, tmp_path):
        result = make_result(metadata={"seed": 5, "nested": {"x": [1, 2]}})
        paths = export_result(result, tmp_path)
        loaded = load_result(paths["result_json"])
        assert loaded.to_dict() == result.to_dict()
        assert loaded.metrics == result.metrics

    def test_json_and_csv_files_agree(self, tmp_path):
        result = make_result()
        paths = export_result(result, tmp_path)
        data = json.loads(paths["result_json"].read_text())
        csv_rows = parse_csv(paths["performance_matrix_csv"].read_text())[1:]
        for i, row in enumerate(data["derived"]["performance_matrix"]["rows"]):
            for j, value in enumerate(row):
                cell = csv_rows[i][2 + j]
                assert (cell == "") == (value is None)
                if value is not None:
                    assert float(cell) == value

    def test_refuses_to_overwrite_and_leaves_old_files_alone(self, tmp_path):
        export_result(make_result(), tmp_path)
        before = {p.name: p.read_text() for p in tmp_path.iterdir()}
        other = make_result(scores={**TASK1_SCORES, (3, "A"): 0.10})
        with pytest.raises(FileExistsError, match="overwrite=True"):
            export_result(other, tmp_path)
        assert {p.name: p.read_text() for p in tmp_path.iterdir()} == before

    def test_one_existing_file_blocks_the_whole_export(self, tmp_path):
        (tmp_path / "result.json").write_text("old")
        with pytest.raises(FileExistsError, match="result.json"):
            export_result(make_result(), tmp_path)
        assert [p.name for p in tmp_path.iterdir()] == ["result.json"]
        assert (tmp_path / "result.json").read_text() == "old"

    def test_overwrite_true_replaces_the_files(self, tmp_path):
        export_result(make_result(), tmp_path)
        other = make_result(scores={**TASK1_SCORES, (3, "A"): 0.10})
        export_result(other, tmp_path, overwrite=True)
        assert load_result(tmp_path / "result.json").to_dict() == other.to_dict()

    @pytest.mark.parametrize("flag", [1, 0, "yes", None])
    def test_overwrite_must_be_a_bool(self, tmp_path, flag):
        with pytest.raises(TypeError, match="overwrite"):
            export_result(make_result(), tmp_path, overwrite=flag)

    def test_target_that_is_a_file_is_rejected(self, tmp_path):
        target = tmp_path / "file.txt"
        target.write_text("x")
        with pytest.raises(NotADirectoryError):
            export_result(make_result(), target)

    def test_rejects_non_results(self, tmp_path):
        with pytest.raises(TypeError):
            export_result({"a": 1}, tmp_path)

    def test_result_json_is_written_last(self, tmp_path, monkeypatch):
        order = []
        real = reporting._atomic_write_text

        def spy(path, text):
            order.append(path.name)
            real(path, text)

        monkeypatch.setattr(reporting, "_atomic_write_text", spy)
        export_result(make_result(), tmp_path)
        assert order[-1] == "result.json"
        assert len(order) == 4

    def test_rendering_failure_writes_nothing_and_creates_no_folder(
        self, tmp_path, monkeypatch
    ):
        def boom(result):
            raise RuntimeError("render failed")

        monkeypatch.setattr(reporting, "render_metrics_csv", boom)
        target = tmp_path / "out"
        with pytest.raises(RuntimeError, match="render failed"):
            export_result(make_result(), target)
        assert not target.exists()

    def test_failed_write_leaves_no_temp_files_and_keeps_the_old_file(
        self, tmp_path, monkeypatch
    ):
        (tmp_path / "result.json").write_text("old")
        (tmp_path / "observations.csv").write_text("old")

        def boom(src, dst):
            raise OSError("disk full")

        monkeypatch.setattr(reporting.os, "replace", boom)
        with pytest.raises(OSError, match="disk full"):
            export_result(make_result(), tmp_path, overwrite=True)
        # The file being written is untouched, and no temporary file is left.
        assert (tmp_path / "observations.csv").read_text() == "old"
        assert not [p for p in tmp_path.iterdir() if p.name.endswith(".tmp")]
        # The old result.json was removed up front, so it cannot claim success.
        assert not (tmp_path / "result.json").exists()

    def test_failed_overwrite_does_not_leave_a_stale_result_json(
        self, tmp_path, monkeypatch
    ):
        # An old export exists; a later file write fails during the overwrite.
        export_result(make_result(), tmp_path)
        other = make_result(scores={**TASK1_SCORES, (3, "A"): 0.10})
        real = reporting._atomic_write_text

        def fail_on_metrics(path, text):
            if path.name == "metrics.csv":
                raise OSError("disk full")
            real(path, text)

        monkeypatch.setattr(reporting, "_atomic_write_text", fail_on_metrics)
        with pytest.raises(OSError, match="disk full"):
            export_result(other, tmp_path, overwrite=True)
        # result.json must be absent: its presence would claim a finished export.
        assert not (tmp_path / "result.json").exists()
        # The CSV written before the failure is the new one, which is why the
        # old result.json had to go.
        assert parse_csv((tmp_path / "observations.csv").read_text())[0][0] == "phase"
        assert (
            reporting.render_observations_csv(other)
            == (tmp_path / "observations.csv").read_text()
        )

    def test_overwrite_with_no_previous_result_json_still_works(self, tmp_path):
        (tmp_path / "metrics.csv").write_text("old")
        export_result(make_result(), tmp_path, overwrite=True)
        assert (tmp_path / "result.json").is_file()

    def test_files_are_world_readable(self, tmp_path):
        paths = export_result(make_result(), tmp_path)
        mode = paths["result_json"].stat().st_mode & 0o777
        assert mode == 0o644


class TestAtomicWrite:
    def test_writes_utf8_text_without_newline_translation(self, tmp_path):
        path = tmp_path / "x.txt"
        reporting._atomic_write_text(path, "a\nbé\n")
        assert path.read_bytes() == "a\nbé\n".encode("utf-8")

    def test_replaces_an_existing_file(self, tmp_path):
        path = tmp_path / "x.txt"
        path.write_text("old")
        reporting._atomic_write_text(path, "new")
        assert path.read_text() == "new"
        assert [p.name for p in tmp_path.iterdir()] == ["x.txt"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


class TestLoad:
    def write(self, tmp_path, mutate):
        paths = export_result(make_result(), tmp_path)
        text = paths["result_json"].read_text()
        paths["result_json"].write_text(mutate(text))
        return paths["result_json"]

    def test_loads_a_valid_file(self, tmp_path):
        path = export_result(make_result(), tmp_path)["result_json"]
        assert load_result(path).metrics == make_result().metrics

    def test_accepts_str_path(self, tmp_path):
        path = export_result(make_result(), tmp_path)["result_json"]
        assert load_result(str(path)).to_dict() == make_result().to_dict()

    def test_hand_edited_number_fails_loudly(self, tmp_path):
        path = self.write(
            tmp_path, lambda t: t.replace('"value": 0.9', '"value": 0.95', 1)
        )
        with pytest.raises(ValueError, match="does not match"):
            load_result(path)

    def test_invalid_json(self, tmp_path):
        path = self.write(tmp_path, lambda t: t[:-20])
        with pytest.raises(ValueError, match="not valid JSON"):
            load_result(path)

    @pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
    def test_non_finite_constants_are_rejected(self, tmp_path, constant):
        path = self.write(tmp_path, lambda t: t.replace("0.8,", constant + ",", 1))
        with pytest.raises(ValueError, match="invalid JSON constant"):
            load_result(path)

    def test_duplicate_keys_are_rejected(self, tmp_path):
        path = self.write(
            tmp_path,
            lambda t: t.replace(
                '"schema_version": 1,', '"schema_version": 1, "schema_version": 1,', 1
            ),
        )
        with pytest.raises(ValueError, match="duplicate key"):
            load_result(path)

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_result(tmp_path / "nope.json")

    def test_not_an_object(self, tmp_path):
        path = tmp_path / "result.json"
        path.write_text("[1, 2]")
        with pytest.raises(TypeError):
            load_result(path)


# ---------------------------------------------------------------------------
# Golden file: the checked-in JSON must match what the code writes today.
# ---------------------------------------------------------------------------


def golden_result():
    return make_result(
        metadata={
            "seed": 0,
            "model_init": "fake scores table (no model)",
            "training": {"epochs": 1, "note": "Task 1 worked example"},
        }
    )


class TestGoldenFile:
    """Fails whenever the result schema changes.

    If the change is intended, bump the schema version where required, then
    regenerate the file with ``CL_FORGETTING_UPDATE_GOLDEN=1 python -m pytest
    tests/test_cl_forgetting_reporting.py -k golden`` and review the diff.
    """

    def test_output_matches_the_checked_in_golden_file(self):
        text = result_to_json(golden_result())
        if os.environ.get("CL_FORGETTING_UPDATE_GOLDEN") == "1":
            GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
            GOLDEN_PATH.write_text(text, encoding="utf-8")
        assert GOLDEN_PATH.read_text(encoding="utf-8") == text

    def test_golden_file_loads_and_verifies(self):
        loaded = load_result(GOLDEN_PATH)
        assert loaded.to_dict() == golden_result().to_dict()

    def test_golden_file_records_the_task1_numbers(self):
        loaded = load_result(GOLDEN_PATH)
        assert metric_by_key(loaded, "acc").value == pytest.approx(0.76)
        assert metric_by_key(loaded, "backward_transfer").value == pytest.approx(-0.135)
        assert metric_by_key(loaded, "average_forgetting").value == pytest.approx(0.135)
        assert metric_by_key(loaded, "forward_transfer").value == pytest.approx(0.06)

    def test_golden_file_keeps_unmeasured_cells_null(self):
        data = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
        assert data["derived"]["performance_matrix"]["rows"][0] == [0.8, None, None]
