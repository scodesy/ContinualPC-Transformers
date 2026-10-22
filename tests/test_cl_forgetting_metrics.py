"""Tests for the Task 1 metrics: hand-calculated values, metric direction,
availability and missing data."""

import json
import random

import pytest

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
    ObservationStore,
    PerformanceMatrix,
    Phase,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)

HIGHER = Direction.HIGHER_IS_BETTER
LOWER = Direction.LOWER_IS_BETTER
NAMES3 = ("A", "B", "C")

# The worked example from the Task 1 document.
TASK1 = PerformanceMatrix(
    NAMES3,
    (
        (0.80, None, None),
        (0.75, 0.85, None),
        (0.60, 0.78, 0.90),
    ),
)

# Task A goes 0.80 -> 0.90 -> 0.60: it improves and then degrades (Task 1, 4.4).
RISE_THEN_FALL = PerformanceMatrix(
    NAMES3,
    (
        (0.80, None, None),
        (0.90, 0.85, None),
        (0.60, 0.78, 0.90),
    ),
)


def values(results):
    return [r.value for r in results]


class TestPerTaskForgetting:
    def test_task1_example(self):
        results = per_task_forgetting(TASK1, HIGHER)
        assert [r.task_name for r in results] == ["A", "B"]
        # F(1) = max(0.80, 0.75) - 0.60 ; F(2) = 0.85 - 0.78
        assert values(results) == pytest.approx([0.20, 0.07])
        assert all(r.name == "forgetting" and r.available for r in results)

    def test_best_later_score_is_used_not_the_score_right_after_learning(self):
        # F(1) = max(0.80, 0.90) - 0.60 = 0.30, as worked in Task 1 section 4.1.
        results = per_task_forgetting(RISE_THEN_FALL, HIGHER)
        assert results[0].value == pytest.approx(0.30)

    def test_forgetting_and_bwt_differ_on_rise_then_fall(self):
        # BWT contribution for A is 0.60 - 0.80 = -0.20, but F(1) = 0.30.
        forgetting = per_task_forgetting(RISE_THEN_FALL, HIGHER)[0].value
        bwt_term = RISE_THEN_FALL.get(3, 1) - RISE_THEN_FALL.get(1, 1)
        assert forgetting == pytest.approx(0.30)
        assert bwt_term == pytest.approx(-0.20)

    def test_not_clamped_negative_when_the_task_ends_better(self):
        matrix = PerformanceMatrix(("A", "B"), ((0.5, None), (0.6, 0.7)))
        assert per_task_forgetting(matrix, HIGHER)[0].value == pytest.approx(-0.1)

    def test_last_task_has_no_forgetting_value(self):
        assert len(per_task_forgetting(TASK1, HIGHER)) == 2

    def test_single_task_gives_no_per_task_results(self):
        assert per_task_forgetting(PerformanceMatrix(("A",), ((0.5,),)), HIGHER) == ()

    def test_two_tasks_minimum_case(self):
        matrix = PerformanceMatrix(("A", "B"), ((0.9, None), (0.7, 0.8)))
        assert per_task_forgetting(matrix, HIGHER)[0].value == pytest.approx(0.2)


class TestAverageForgetting:
    def test_task1_example(self):
        result = average_forgetting(TASK1, HIGHER)
        assert result.available
        assert result.value == pytest.approx(0.135)  # (0.20 + 0.07) / 2

    def test_rise_then_fall_example(self):
        # (0.30 + 0.07) / 2
        assert average_forgetting(RISE_THEN_FALL, HIGHER).value == pytest.approx(0.185)

    def test_single_task_is_unavailable_with_reason(self):
        result = average_forgetting(PerformanceMatrix(("A",), ((0.5,),)), HIGHER)
        assert not result.available
        assert result.value is None
        assert "at least 2 tasks" in result.reason


class TestFinalAveragePerformance:
    def test_task1_example(self):
        result = final_average_performance(TASK1)
        assert result.available
        assert result.value == pytest.approx(0.76)  # (0.60 + 0.78 + 0.90) / 3
        assert result.space == "raw"

    def test_single_task_is_available(self):
        matrix = PerformanceMatrix(("A",), ((0.5,),))
        assert final_average_performance(matrix).value == pytest.approx(0.5)

    def test_is_in_raw_units_whatever_the_direction(self):
        matrix = PerformanceMatrix(("A", "B"), ((10.0, None), (15.0, 9.0)))
        assert final_average_performance(matrix).value == pytest.approx(12.0)


class TestBackwardTransfer:
    def test_task1_example(self):
        result = backward_transfer(TASK1, HIGHER)
        # ((0.60 - 0.80) + (0.78 - 0.85)) / 2
        assert result.value == pytest.approx(-0.135)

    def test_rise_then_fall_example(self):
        # ((0.60 - 0.80) + (0.78 - 0.85)) / 2: the 0.90 in between is ignored.
        assert backward_transfer(RISE_THEN_FALL, HIGHER).value == pytest.approx(-0.135)

    def test_single_task_is_unavailable(self):
        result = backward_transfer(PerformanceMatrix(("A",), ((0.5,),)), HIGHER)
        assert not result.available
        assert "at least 2 tasks" in result.reason

    def test_two_tasks_equals_minus_forgetting_when_nothing_in_between(self):
        matrix = PerformanceMatrix(("A", "B"), ((0.9, None), (0.7, 0.8)))
        assert backward_transfer(matrix, HIGHER).value == pytest.approx(-0.2)


class TestForwardTransfer:
    PRE = {"B": 0.45, "C": 0.52}
    BASE = {"B": 0.40, "C": 0.35}

    def test_hand_calculated_example(self):
        # ((0.45 - 0.40) + (0.52 - 0.35)) / 2 = (0.05 + 0.17) / 2
        result = forward_transfer(NAMES3, HIGHER, self.PRE, self.BASE)
        assert result.available
        assert result.value == pytest.approx(0.11)

    def test_single_task_is_unavailable(self):
        result = forward_transfer(("A",), HIGHER, {}, {})
        assert not result.available
        assert "at least 2 tasks" in result.reason

    def test_missing_baseline_is_unavailable_and_named(self):
        result = forward_transfer(NAMES3, HIGHER, self.PRE, {"B": 0.40})
        assert not result.available
        assert "B(3)" in result.reason and "baseline" in result.reason

    def test_missing_pre_task_score_is_unavailable_and_named(self):
        result = forward_transfer(NAMES3, HIGHER, {"C": 0.52}, self.BASE)
        assert not result.available
        assert "A(1, 2)" in result.reason

    def test_a_subset_is_never_averaged(self):
        # Only the T2 terms exist; the answer must not be 0.05.
        result = forward_transfer(NAMES3, HIGHER, {"B": 0.45}, {"B": 0.40})
        assert not result.available
        assert result.value is None

    @pytest.mark.parametrize("bad_score", [True, "0.4", None])
    def test_non_numeric_score_rejected(self, bad_score):
        with pytest.raises(TypeError, match="real number"):
            forward_transfer(("A", "B"), HIGHER, {"B": bad_score}, {"B": 0.4})
        with pytest.raises(TypeError, match="real number"):
            forward_transfer(("A", "B"), HIGHER, {"B": 0.4}, {"B": bad_score})

    @pytest.mark.parametrize("bad_score", [float("nan"), float("inf")])
    def test_non_finite_score_rejected(self, bad_score):
        with pytest.raises(ValueError, match="finite"):
            forward_transfer(("A", "B"), HIGHER, {"B": bad_score}, {"B": 0.4})

    def test_scores_must_be_mappings(self):
        with pytest.raises(TypeError, match="mappings"):
            forward_transfer(("A", "B"), HIGHER, [0.4], {"B": 0.4})

    def test_lower_is_better_improvement_is_positive_transfer(self):
        # Perplexity 20 -> 15 before training the task is helpful transfer: +5.
        result = forward_transfer(("A", "B"), LOWER, {"B": 15.0}, {"B": 20.0})
        assert result.value == pytest.approx(5.0)

    def test_lower_is_better_worsening_is_negative_transfer(self):
        result = forward_transfer(("A", "B"), LOWER, {"B": 25.0}, {"B": 20.0})
        assert result.value == pytest.approx(-5.0)


class TestMetricDirection:
    # Perplexity (lower is better): A goes 10 -> 12 -> 15, B goes 8 -> 9, C is 7.
    PERPLEXITY = PerformanceMatrix(
        NAMES3,
        (
            (10.0, None, None),
            (12.0, 8.0, None),
            (15.0, 9.0, 7.0),
        ),
    )

    def test_forgetting_is_positive_degradation_for_lower_is_better(self):
        results = per_task_forgetting(self.PERPLEXITY, LOWER)
        # F(1) = max(-10, -12) - (-15) = 5 ; F(2) = -8 - (-9) = 1
        assert values(results) == pytest.approx([5.0, 1.0])
        assert average_forgetting(self.PERPLEXITY, LOWER).value == pytest.approx(3.0)

    def test_bwt_is_negative_for_net_loss_for_lower_is_better(self):
        # ((-15 + 10) + (-9 + 8)) / 2 = -3
        result = backward_transfer(self.PERPLEXITY, LOWER)
        assert result.value == pytest.approx(-3.0)

    def test_final_average_stays_in_raw_units(self):
        result = final_average_performance(self.PERPLEXITY)
        assert result.value == pytest.approx(31 / 3)  # mean perplexity
        assert result.space == "raw"

    def test_results_state_their_scale(self):
        assert per_task_forgetting(self.PERPLEXITY, LOWER)[0].space == "normalized"
        assert backward_transfer(self.PERPLEXITY, LOWER).space == "normalized"

    def test_negated_matrix_with_opposite_direction_gives_identical_metrics(self):
        flipped = TASK1.scaled(-1)
        assert values(per_task_forgetting(flipped, LOWER)) == pytest.approx(
            values(per_task_forgetting(TASK1, HIGHER))
        )
        assert backward_transfer(flipped, LOWER).value == pytest.approx(
            backward_transfer(TASK1, HIGHER).value
        )
        assert average_forgetting(flipped, LOWER).value == pytest.approx(
            average_forgetting(TASK1, HIGHER).value
        )

    def test_a_wrong_direction_type_is_rejected(self):
        with pytest.raises(TypeError, match="direction"):
            per_task_forgetting(TASK1, "higher_is_better")
        with pytest.raises(TypeError, match="direction"):
            forward_transfer(NAMES3, "lower", {}, {})


class TestMissingData:
    def test_empty_matrix_makes_everything_unavailable_never_zero(self):
        empty = PerformanceMatrix(NAMES3, tuple((None,) * 3 for _ in range(3)))
        results = list(per_task_forgetting(empty, HIGHER))
        results += [
            average_forgetting(empty, HIGHER),
            final_average_performance(empty),
            backward_transfer(empty, HIGHER),
        ]
        assert all(not r.available and r.value is None for r in results)
        assert all(r.reason for r in results)

    def test_missing_middle_score_blocks_only_what_needs_it(self):
        # Remove A(2, 1): F(1) needs it, but BWT, F(2) and the final average do not.
        matrix = PerformanceMatrix(
            NAMES3,
            (
                (0.80, None, None),
                (None, 0.85, None),
                (0.60, 0.78, 0.90),
            ),
        )
        forgetting = per_task_forgetting(matrix, HIGHER)
        assert not forgetting[0].available
        assert "A(2, 1)" in forgetting[0].reason
        assert forgetting[1].value == pytest.approx(0.07)
        average = average_forgetting(matrix, HIGHER)
        assert not average.available
        assert average.reason == (
            "per-task forgetting is unavailable for: A (missing scores: A(2, 1))"
        )
        assert backward_transfer(matrix, HIGHER).value == pytest.approx(-0.135)
        assert final_average_performance(matrix).value == pytest.approx(0.76)

    def test_average_forgetting_reason_keeps_every_tasks_missing_cells(self):
        matrix = PerformanceMatrix(
            ("T1", "T2", "T3"),
            (
                (0.80, None, None),
                (None, 0.85, None),
                (0.60, None, 0.90),
            ),
        )
        average = average_forgetting(matrix, HIGHER)
        assert not average.available
        assert average.reason == (
            "per-task forgetting is unavailable for: "
            "T1 (missing scores: A(2, 1)); T2 (missing scores: A(3, 2))"
        )

    def test_average_forgetting_reason_carries_a_non_finite_explanation(self):
        matrix = PerformanceMatrix(("A", "B"), ((-1e308, None), (1e308, 0.0)))
        average = average_forgetting(matrix, HIGHER)
        assert not average.available
        assert "A (the result is not finite" in average.reason

    def test_missing_final_score_blocks_the_final_average(self):
        matrix = PerformanceMatrix(
            NAMES3,
            (
                (0.80, None, None),
                (0.75, 0.85, None),
                (0.60, 0.78, None),
            ),
        )
        result = final_average_performance(matrix)
        assert not result.available
        assert "A(3, 3)" in result.reason
        assert backward_transfer(matrix, HIGHER).available  # needs j <= N-1 only

    def test_missing_just_learned_score_blocks_bwt(self):
        matrix = PerformanceMatrix(
            NAMES3,
            (
                (None, None, None),
                (0.75, 0.85, None),
                (0.60, 0.78, 0.90),
            ),
        )
        result = backward_transfer(matrix, HIGHER)
        assert not result.available
        assert "A(1, 1)" in result.reason

    def test_overflow_is_reported_not_returned_as_infinity(self):
        matrix = PerformanceMatrix(("A", "B"), ((-1e308, None), (1e308, 0.0)))
        result = per_task_forgetting(matrix, HIGHER)[0]
        assert not result.available
        assert "not finite" in result.reason


def independent_expected(rows, sign):
    """Straightforward restatement of the Task 1 formulas, for cross-checking."""
    n = len(rows)
    s = [[None if v is None else sign * v for v in row] for row in rows]
    forgetting = []
    for j in range(1, n):
        cells = [s[k - 1][j - 1] for k in range(j, n + 1)]
        if any(c is None for c in cells):
            forgetting.append(None)
        else:
            forgetting.append(max(cells[:-1]) - cells[-1])
    needed = [s[n - 1][j - 1] for j in range(1, n)] + [
        s[j - 1][j - 1] for j in range(1, n)
    ]
    bwt = None
    if n > 1 and not any(c is None for c in needed):
        bwt = sum(s[n - 1][j - 1] - s[j - 1][j - 1] for j in range(1, n)) / (n - 1)
    final_cells = [rows[n - 1][j - 1] for j in range(1, n + 1)]
    final = None if any(c is None for c in final_cells) else sum(final_cells) / n
    return forgetting, bwt, final


class TestAgainstIndependentFormulas:
    @pytest.mark.parametrize("direction", [HIGHER, LOWER])
    @pytest.mark.parametrize("n", [2, 3, 4, 5])
    def test_random_matrices_with_random_missing_cells(self, n, direction):
        rng = random.Random(1000 * n + direction.sign)
        names = tuple(f"T{k}" for k in range(1, n + 1))
        for _ in range(40):
            rows = tuple(
                tuple(
                    (
                        (
                            round(rng.uniform(0.1, 20.0), 3)
                            if rng.random() > 0.2
                            else None
                        )
                        if j <= i
                        else None
                    )
                    for j in range(1, n + 1)
                )
                for i in range(1, n + 1)
            )
            matrix = PerformanceMatrix(names, rows)
            exp_forgetting, exp_bwt, exp_final = independent_expected(
                rows, direction.sign
            )

            results = per_task_forgetting(matrix, direction)
            for result, expected in zip(results, exp_forgetting):
                if expected is None:
                    assert not result.available
                else:
                    assert result.value == pytest.approx(expected)

            average = average_forgetting(matrix, direction)
            if any(e is None for e in exp_forgetting):
                assert not average.available
            else:
                assert average.value == pytest.approx(sum(exp_forgetting) / (n - 1))

            bwt = backward_transfer(matrix, direction)
            if exp_bwt is None:
                assert not bwt.available
            else:
                assert bwt.value == pytest.approx(exp_bwt)

            final = final_average_performance(matrix)
            if exp_final is None:
                assert not final.available
            else:
                assert final.value == pytest.approx(exp_final)


class TestMetricResult:
    def test_available_needs_a_finite_float_and_no_reason(self):
        with pytest.raises(TypeError, match="finite float"):
            MetricResult("x", Status.AVAILABLE, 1)  # int, not float
        with pytest.raises(TypeError, match="finite float"):
            MetricResult("x", Status.AVAILABLE, True)
        with pytest.raises(TypeError, match="finite float"):
            MetricResult("x", Status.AVAILABLE, float("nan"))
        with pytest.raises(TypeError, match="finite float"):
            MetricResult("x", Status.AVAILABLE, None)
        with pytest.raises(ValueError, match="must not have a reason"):
            MetricResult("x", Status.AVAILABLE, 1.0, "why")

    def test_unavailable_needs_a_reason_and_no_value(self):
        with pytest.raises(ValueError, match="needs a reason"):
            MetricResult("x", Status.UNAVAILABLE)
        with pytest.raises(ValueError, match="must not have a value"):
            MetricResult("x", Status.UNAVAILABLE, 0.0, "why")

    def test_bad_fields_rejected(self):
        with pytest.raises(ValueError, match="name"):
            MetricResult("", Status.UNAVAILABLE, None, "why")
        with pytest.raises(TypeError, match="Status"):
            MetricResult("x", "available", 1.0)
        with pytest.raises(ValueError, match="space"):
            MetricResult("x", Status.AVAILABLE, 1.0, None, None, "weird")
        with pytest.raises(ValueError, match="task_name"):
            MetricResult("x", Status.AVAILABLE, 1.0, None, "")

    def test_to_dict_uses_null_for_an_unavailable_value(self):
        result = MetricResult("x", Status.UNAVAILABLE, None, "needs A(1, 1)")
        assert result.to_dict() == {
            "name": "x",
            "task_name": None,
            "status": "unavailable",
            "value": None,
            "reason": "needs A(1, 1)",
            "space": "normalized",
        }


def make_store(**overrides):
    kwargs = dict(
        task_names=NAMES3,
        metric_name="accuracy",
        metric_direction=HIGHER,
    )
    kwargs.update(overrides)
    return ObservationStore(BenchmarkProtocol(**kwargs))


def fill_task1(store):
    cells = {
        (1, "A"): 0.80,
        (2, "A"): 0.75,
        (2, "B"): 0.85,
        (3, "A"): 0.60,
        (3, "B"): 0.78,
        (3, "C"): 0.90,
    }
    for (stage, name), value in cells.items():
        store.record(Phase.POST_TASK, stage, name, value)


class TestComputeMetrics:
    def test_task1_example_end_to_end(self):
        store = make_store()
        fill_task1(store)
        metrics = compute_metrics(store)
        assert isinstance(metrics, BenchmarkMetrics)
        assert values(metrics.per_task_forgetting) == pytest.approx([0.20, 0.07])
        assert metrics.average_forgetting.value == pytest.approx(0.135)
        assert metrics.final_average_performance.value == pytest.approx(0.76)
        assert metrics.acc.name == "acc"
        assert metrics.acc.value == pytest.approx(0.76)
        assert metrics.backward_transfer.value == pytest.approx(-0.135)

    def test_forward_transfer_not_measured_is_unavailable_with_reason(self):
        store = make_store()
        fill_task1(store)
        result = compute_metrics(store).forward_transfer
        assert not result.available
        assert "not measured" in result.reason

    def test_forward_transfer_uses_baseline_and_pre_task_scores(self):
        store = make_store(measure_forward_transfer=True)
        fill_task1(store)
        store.record(Phase.BASELINE, 0, "B", 0.40)
        store.record(Phase.BASELINE, 0, "C", 0.35)
        store.record(Phase.PRE_TASK, 1, "B", 0.45)  # A(1, 2)
        store.record(Phase.PRE_TASK, 2, "C", 0.52)  # A(2, 3)
        assert compute_metrics(store).forward_transfer.value == pytest.approx(0.11)

    def test_forward_transfer_with_a_missing_baseline_is_unavailable(self):
        store = make_store(measure_forward_transfer=True)
        fill_task1(store)
        store.record(Phase.PRE_TASK, 1, "B", 0.45)
        result = compute_metrics(store).forward_transfer
        assert not result.available
        assert "baseline" in result.reason

    def test_acc_exists_only_for_the_accuracy_metric(self):
        store = make_store(metric_name="f1")
        fill_task1(store)
        metrics = compute_metrics(store)
        assert metrics.acc is None
        assert metrics.final_average_performance.value == pytest.approx(0.76)
        assert "acc" not in [r.name for r in metrics.all_results()]

    def test_lower_is_better_store_uses_its_protocol_direction(self):
        store = make_store(metric_name="perplexity", metric_direction=LOWER)
        cells = {
            (1, "A"): 10.0,
            (2, "A"): 12.0,
            (2, "B"): 8.0,
            (3, "A"): 15.0,
            (3, "B"): 9.0,
            (3, "C"): 7.0,
        }
        for (stage, name), value in cells.items():
            store.record(Phase.POST_TASK, stage, name, value)
        metrics = compute_metrics(store)
        assert metrics.average_forgetting.value == pytest.approx(3.0)
        assert metrics.backward_transfer.value == pytest.approx(-3.0)
        assert metrics.final_average_performance.value == pytest.approx(31 / 3)
        assert metrics.acc is None

    def test_partial_run_reports_what_it_can_and_explains_the_rest(self):
        store = make_store()
        store.record(Phase.POST_TASK, 1, "A", 0.8)
        store.record(Phase.POST_TASK, 2, "A", 0.75)
        store.record(Phase.POST_TASK, 2, "B", 0.85)  # stage 3 not run yet
        metrics = compute_metrics(store)
        assert not metrics.final_average_performance.available
        assert not metrics.backward_transfer.available
        assert not metrics.average_forgetting.available
        assert all(r.reason for r in metrics.all_results() if not r.available)

    def test_single_task_run(self):
        store = make_store(task_names=("A",))
        store.record(Phase.POST_TASK, 1, "A", 0.9)
        metrics = compute_metrics(store)
        assert metrics.per_task_forgetting == ()
        assert metrics.final_average_performance.value == pytest.approx(0.9)
        assert not metrics.average_forgetting.available
        assert not metrics.backward_transfer.available
        assert not metrics.forward_transfer.available

    def test_all_results_order_and_names(self):
        store = make_store()
        fill_task1(store)
        names = [r.name for r in compute_metrics(store).all_results()]
        assert names == [
            "forgetting",
            "forgetting",
            "average_forgetting",
            "final_average_performance",
            "acc",
            "backward_transfer",
            "forward_transfer",
        ]

    def test_to_dict_is_json_serializable(self):
        store = make_store()
        fill_task1(store)
        data = json.loads(json.dumps(compute_metrics(store).to_dict()))
        assert data["metric_name"] == "accuracy"
        assert data["metric_direction"] == "higher_is_better"
        by_name = {(m["name"], m["task_name"]): m for m in data["metrics"]}
        assert by_name[("forgetting", "A")]["value"] == pytest.approx(0.20)
        assert by_name[("forward_transfer", None)]["value"] is None
        assert by_name[("forward_transfer", None)]["status"] == "unavailable"

    def test_a_non_store_is_rejected(self):
        with pytest.raises(TypeError, match="ObservationStore"):
            compute_metrics(TASK1)
