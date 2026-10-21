"""Tests for canonical observations and the performance matrix derived from them."""

import dataclasses

import pytest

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

POST = Phase.POST_TASK
PRE = Phase.PRE_TASK
BASE = Phase.BASELINE

# The worked example from the Task 1 document: (stage i, task) -> A(i, j).
TASK1_EXAMPLE = {
    (1, "A"): 0.80,
    (2, "A"): 0.75,
    (2, "B"): 0.85,
    (3, "A"): 0.60,
    (3, "B"): 0.78,
    (3, "C"): 0.90,
}


def make_store(**overrides):
    kwargs = dict(
        task_names=("A", "B", "C"),
        metric_name="accuracy",
        metric_direction=Direction.HIGHER_IS_BETTER,
    )
    kwargs.update(overrides)
    return ObservationStore(BenchmarkProtocol(**kwargs))


def fill_task1_example(store):
    for (stage, name), value in TASK1_EXAMPLE.items():
        store.record(POST, stage, name, value)


class TestMatrixFromObservations:
    def test_task1_example_orientation(self):
        store = make_store()
        fill_task1_example(store)
        matrix = store.performance_matrix()
        assert matrix.rows == (
            (0.80, None, None),
            (0.75, 0.85, None),
            (0.60, 0.78, 0.90),
        )
        # Rows are training stages, columns are evaluated tasks.
        assert matrix.get(1, 1) == 0.80  # A right after learning it
        assert matrix.get(3, 1) == 0.60  # A after all three tasks
        assert matrix.get(2, 2) == 0.85

    def test_unevaluated_future_cells_are_missing_not_zero(self):
        store = make_store()
        fill_task1_example(store)
        matrix = store.performance_matrix()
        for stage in range(1, 4):
            for task in range(stage + 1, 4):
                assert matrix.get(stage, task) is None

    def test_empty_store_gives_all_missing(self):
        matrix = make_store().performance_matrix()
        assert all(v is None for row in matrix.rows for v in row)

    def test_unrecorded_cell_stays_missing_when_others_are_recorded(self):
        store = make_store()
        store.record(POST, 1, "A", 0.8)
        matrix = store.performance_matrix()
        assert matrix.get(2, 1) is None
        assert matrix.get(2, 2) is None

    def test_recording_order_does_not_change_the_matrix(self):
        forward, backward = make_store(), make_store()
        for (stage, name), value in TASK1_EXAMPLE.items():
            forward.record(POST, stage, name, value)
        for (stage, name), value in reversed(list(TASK1_EXAMPLE.items())):
            backward.record(POST, stage, name, value)
        assert forward.performance_matrix() == backward.performance_matrix()

    def test_matrix_uses_protocol_task_order(self):
        matrix = make_store(task_names=("X", "Y")).performance_matrix()
        assert matrix.task_names == ("X", "Y")

    def test_matrix_is_a_snapshot(self):
        store = make_store()
        before = store.performance_matrix()
        store.record(POST, 1, "A", 0.8)
        assert before.get(1, 1) is None
        assert store.performance_matrix().get(1, 1) == 0.8


class TestRecordValidation:
    def test_record_returns_the_stored_observation(self):
        store = make_store()
        observation = store.record(POST, 2, "B", 0.85)
        assert observation == Observation(POST, 2, "B", 0.85)

    def test_int_value_is_stored_as_float(self):
        store = make_store()
        observation = store.record(POST, 1, "A", 1)
        assert observation.value == 1.0
        assert isinstance(observation.value, float)

    def test_numpy_scalar_is_converted_to_float(self):
        np = pytest.importorskip("numpy")
        store = make_store()
        observation = store.record(POST, 1, "A", np.float32(0.5))
        assert type(observation.value) is float
        assert observation.value == 0.5

    @pytest.mark.parametrize("bad_value", ["0.5", None, True, [0.5]])
    def test_non_numeric_value_rejected(self, bad_value):
        with pytest.raises(TypeError, match="real number"):
            make_store().record(POST, 1, "A", bad_value)

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
    def test_non_finite_value_rejected(self, bad_value):
        store = make_store()
        with pytest.raises(ValueError, match="finite"):
            store.record(POST, 1, "A", bad_value)
        assert len(store) == 0

    def test_unknown_task_rejected(self):
        with pytest.raises(ValueError, match="Unknown task 'Z'"):
            make_store().record(POST, 1, "Z", 0.5)

    def test_string_phase_rejected(self):
        with pytest.raises(TypeError, match="phase must be a Phase"):
            make_store().record("post_task", 1, "A", 0.5)

    @pytest.mark.parametrize("bad_stage", [True, 1.5, "1", None, -1])
    def test_bad_stage_type_rejected(self, bad_stage):
        with pytest.raises(TypeError, match="stage must be an int"):
            make_store().record(POST, bad_stage, "A", 0.5)

    @pytest.mark.parametrize("stage", [0, 4])
    def test_post_task_stage_out_of_range_rejected(self, stage):
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            make_store().record(POST, stage, "A", 0.5)

    def test_score_for_a_task_not_yet_learned_rejected(self):
        # After stage 1 only task A has been learned, so B cannot be a post-task cell.
        store = make_store()
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            store.record(POST, 1, "B", 0.5)
        assert len(store) == 0


class TestDuplicates:
    def test_identical_repeat_is_a_no_op(self):
        store = make_store()
        store.record(POST, 1, "A", 0.8)
        store.record(POST, 1, "A", 0.8)
        assert len(store) == 1

    def test_conflicting_duplicate_rejected_and_original_kept(self):
        store = make_store()
        store.record(POST, 1, "A", 0.8)
        with pytest.raises(ValueError, match="conflicting duplicate"):
            store.record(POST, 1, "A", 0.9)
        assert store.get(POST, 1, "A") == 0.8

    def test_same_task_at_different_stages_is_not_a_duplicate(self):
        store = make_store()
        store.record(POST, 1, "A", 0.8)
        store.record(POST, 2, "A", 0.75)
        assert len(store) == 2


class TestBaselineAndPreTask:
    def test_baseline_rejected_when_forward_transfer_is_off(self):
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            make_store().record(BASE, 0, "B", 0.4)

    def test_pre_task_rejected_when_forward_transfer_is_off(self):
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            make_store().record(PRE, 1, "B", 0.45)

    def test_baseline_accepted_for_every_task_except_the_first(self):
        store = make_store(measure_forward_transfer=True)
        store.record(BASE, 0, "B", 0.40)
        store.record(BASE, 0, "C", 0.35)
        assert store.baseline_scores() == {"B": 0.40, "C": 0.35}

    def test_baseline_for_first_task_rejected(self):
        store = make_store(measure_forward_transfer=True)
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            store.record(BASE, 0, "A", 0.3)

    def test_baseline_must_be_at_stage_zero(self):
        store = make_store(measure_forward_transfer=True)
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            store.record(BASE, 1, "B", 0.4)

    def test_pre_task_scores_are_keyed_by_the_task_about_to_be_trained(self):
        store = make_store(measure_forward_transfer=True)
        store.record(PRE, 1, "B", 0.45)  # A(1, 2): after T1, before T2
        store.record(PRE, 2, "C", 0.50)  # A(2, 3): after T2, before T3
        assert store.pre_task_scores() == {"B": 0.45, "C": 0.50}

    @pytest.mark.parametrize(
        "stage, name", [(1, "C"), (2, "B"), (0, "B"), (3, "C"), (3, "A")]
    )
    def test_pre_task_cell_must_be_the_next_task(self, stage, name):
        store = make_store(measure_forward_transfer=True)
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            store.record(PRE, stage, name, 0.5)

    def test_baseline_and_pre_task_never_enter_the_matrix(self):
        store = make_store(measure_forward_transfer=True)
        store.record(BASE, 0, "B", 0.40)
        store.record(PRE, 1, "B", 0.45)
        matrix = store.performance_matrix()
        assert all(v is None for row in matrix.rows for v in row)
        assert matrix.get(1, 2) is None  # A(1, 2) is a pre-task score, not matrix A

    def test_baseline_and_post_task_for_the_same_task_do_not_conflict(self):
        store = make_store(measure_forward_transfer=True)
        store.record(BASE, 0, "B", 0.40)
        store.record(POST, 1, "A", 0.80)
        store.record(POST, 2, "B", 0.85)
        assert store.baseline_scores() == {"B": 0.40}
        assert store.performance_matrix().get(2, 2) == 0.85

    def test_scores_missing_from_a_partial_run_are_left_out(self):
        store = make_store(measure_forward_transfer=True)
        store.record(BASE, 0, "C", 0.35)
        assert store.baseline_scores() == {"C": 0.35}
        assert store.pre_task_scores() == {}


class TestRecordingIsAtomic:
    @pytest.mark.parametrize(
        "args",
        [
            ("post_task", 1, "A", 0.5),  # string instead of a Phase
            (POST, True, "A", 0.5),  # stage of the wrong type
            (POST, 1, "Z", 0.5),  # unknown task
            (POST, 1, "B", 0.5),  # task not yet learned at that stage
            (POST, 1, "A", float("nan")),  # non-finite value
            (POST, 1, "A", "0.5"),  # non-numeric value
            (POST, 1, "A", 0.99),  # conflicts with the recorded 0.8
            (BASE, 0, "A", 0.3),  # baseline for the first task is not scheduled
            (PRE, 1, "C", 0.5),  # pre-task cell for the wrong task
        ],
    )
    def test_rejected_record_leaves_the_store_unchanged(self, args):
        store = make_store(measure_forward_transfer=True)
        store.record(POST, 1, "A", 0.8)
        store.record(BASE, 0, "B", 0.4)
        store.record(PRE, 1, "B", 0.45)
        observations = store.observations
        matrix = store.performance_matrix()
        baseline = store.baseline_scores()
        pre_task = store.pre_task_scores()

        with pytest.raises((TypeError, ValueError)):
            store.record(*args)

        assert store.observations == observations
        assert store.performance_matrix() == matrix
        assert store.baseline_scores() == baseline
        assert store.pre_task_scores() == pre_task
        assert len(store) == 3


class TestOneMetricPerStore:
    def test_store_exposes_its_single_configured_metric(self):
        store = make_store(
            metric_name="perplexity", metric_direction=Direction.LOWER_IS_BETTER
        )
        assert store.protocol.metric_name == "perplexity"
        assert store.protocol.metric_direction is Direction.LOWER_IS_BETTER

    def test_observations_carry_no_metric_name(self):
        # The metric lives on the protocol, so one store means one metric.
        names = [field.name for field in dataclasses.fields(Observation)]
        assert names == ["phase", "stage", "task_name", "value"]

    def test_stores_for_different_metrics_are_independent(self):
        accuracy = make_store(metric_name="accuracy")
        perplexity = make_store(
            metric_name="perplexity", metric_direction=Direction.LOWER_IS_BETTER
        )
        accuracy.record(POST, 1, "A", 0.8)
        perplexity.record(POST, 1, "A", 12.5)
        assert accuracy.performance_matrix().get(1, 1) == 0.8
        assert perplexity.performance_matrix().get(1, 1) == 12.5
        assert len(accuracy) == len(perplexity) == 1


def expected_cells(task_names, forward_transfer):
    """The scheduled (phase, stage, task) cells, derived from the Task 1 rules.

    Written independently of BenchmarkProtocol so the two can check each other.
    """
    n = len(task_names)
    cells = set()
    for i in range(1, n + 1):
        for j in range(1, i + 1):
            cells.add((POST, i, task_names[j - 1]))  # A(i, j) for j <= i
    if forward_transfer:
        for j in range(2, n + 1):
            cells.add((BASE, 0, task_names[j - 1]))  # B(j)
            cells.add((PRE, j - 1, task_names[j - 1]))  # A(j - 1, j)
    return cells


class TestScheduleInvariants:
    @pytest.mark.parametrize("forward_transfer", [False, True])
    @pytest.mark.parametrize("n", [1, 2, 3, 4])
    def test_store_accepts_exactly_the_scheduled_cells(self, n, forward_transfer):
        names = tuple(f"T{k}" for k in range(1, n + 1))
        expected = expected_cells(names, forward_transfer)
        for phase in Phase:
            for stage in range(0, n + 2):
                for name in names:
                    store = make_store(
                        task_names=names, measure_forward_transfer=forward_transfer
                    )
                    try:
                        store.record(phase, stage, name, 0.5)
                        accepted = True
                    except ValueError:
                        accepted = False
                    assert accepted == ((phase, stage, name) in expected), (
                        phase,
                        stage,
                        name,
                    )

    def test_scheduled_cell_counts(self):
        names = ("A", "B", "C")
        assert len(expected_cells(names, False)) == 6  # N(N+1)/2
        assert len(expected_cells(names, True)) == 6 + 2 + 2  # + B(j) + A(j-1, j)

    def test_first_stage_scores_task_one_and_pre_scores_task_two(self):
        store = make_store(measure_forward_transfer=True)
        store.record(POST, 1, "A", 0.8)
        store.record(PRE, 1, "B", 0.45)
        with pytest.raises(ValueError):
            store.record(POST, 1, "B", 0.5)

    def test_final_stage_scores_every_task_and_has_no_pre_task_cell(self):
        store = make_store(measure_forward_transfer=True)
        for name in ("A", "B", "C"):
            store.record(POST, 3, name, 0.5)
        for name in ("A", "B", "C"):
            with pytest.raises(ValueError):
                store.record(PRE, 3, name, 0.5)


class TestForwardTransferInputs:
    def test_pre_task_score_is_the_one_taken_after_j_minus_1_tasks(self):
        names = ("T1", "T2", "T3", "T4")
        store = make_store(task_names=names, measure_forward_transfer=True)
        baseline = {"T2": 0.40, "T3": 0.35, "T4": 0.30}
        pre_task = {"T2": 0.45, "T3": 0.52, "T4": 0.61}
        for j in range(2, 5):
            name = names[j - 1]
            store.record(BASE, 0, name, baseline[name])
            store.record(PRE, j - 1, name, pre_task[name])  # A(j-1, j)

        for j in range(2, 5):
            name = names[j - 1]
            assert store.get(PRE, j - 1, name) == pre_task[name]
            assert store.performance_matrix().get(j - 1, j) is None
        assert store.pre_task_scores() == pre_task
        assert store.baseline_scores() == baseline

        # Hand-calculated FWT inputs: A(j-1, j) - B(j) = 0.05, 0.17, 0.31.
        terms = [
            store.pre_task_scores()[n] - store.baseline_scores()[n] for n in names[1:]
        ]
        assert terms == pytest.approx([0.05, 0.17, 0.31])
        assert sum(terms) / (len(names) - 1) == pytest.approx(0.53 / 3)


class TestObservationListing:
    def test_observations_are_returned_in_recording_order(self):
        store = make_store()
        store.record(POST, 1, "A", 0.8)
        store.record(POST, 2, "B", 0.85)
        store.record(POST, 2, "A", 0.75)
        assert store.observations == (
            Observation(POST, 1, "A", 0.8),
            Observation(POST, 2, "B", 0.85),
            Observation(POST, 2, "A", 0.75),
        )

    def test_observation_is_immutable(self):
        observation = Observation(POST, 1, "A", 0.8)
        with pytest.raises(dataclasses.FrozenInstanceError):
            observation.value = 0.9

    def test_observation_rejects_non_float_value(self):
        with pytest.raises(TypeError, match="finite float"):
            Observation(POST, 1, "A", 1)

    def test_phase_values(self):
        assert [p.value for p in Phase] == ["baseline", "pre_task", "post_task"]


class TestPerformanceMatrix:
    def make_matrix(self):
        return PerformanceMatrix(("A", "B"), ((1.0, None), (2.0, 3.0)))

    def test_scaled_keeps_missing_cells_missing(self):
        scaled = self.make_matrix().scaled(-1)
        assert scaled.rows == ((-1.0, None), (-2.0, -3.0))

    def test_scaled_by_direction_sign_for_lower_is_better(self):
        matrix = PerformanceMatrix(("A",), ((12.0,),))
        assert matrix.scaled(Direction.LOWER_IS_BETTER.sign).get(1, 1) == -12.0
        assert matrix.scaled(Direction.HIGHER_IS_BETTER.sign).get(1, 1) == 12.0

    def test_scaled_does_not_change_the_original(self):
        matrix = self.make_matrix()
        matrix.scaled(-1)
        assert matrix.get(1, 1) == 1.0

    @pytest.mark.parametrize("stage, task", [(0, 1), (3, 1), (1, 0), (1, 3)])
    def test_get_out_of_range_rejected(self, stage, task):
        with pytest.raises(ValueError, match="between 1 and 2"):
            self.make_matrix().get(stage, task)

    @pytest.mark.parametrize("bad_index", [True, 1.0, "1", None])
    def test_get_non_int_index_rejected(self, bad_index):
        with pytest.raises(TypeError, match="must be an int"):
            self.make_matrix().get(bad_index, 1)
        with pytest.raises(TypeError, match="must be an int"):
            self.make_matrix().get(1, bad_index)

    def test_wrong_shape_rejected(self):
        with pytest.raises(ValueError, match="2 x 2"):
            PerformanceMatrix(("A", "B"), ((1.0, None),))
        with pytest.raises(ValueError, match="2 x 2"):
            PerformanceMatrix(("A", "B"), ((1.0,), (2.0, 3.0)))

    def test_matrix_is_immutable(self):
        with pytest.raises(dataclasses.FrozenInstanceError):
            self.make_matrix().rows = ()

    def test_hand_built_matrix_with_missing_cells_and_ints_is_valid(self):
        matrix = PerformanceMatrix(("A", "B"), ((1, None), (0.5, 2)))
        assert matrix.get(1, 1) == 1
        assert matrix.get(1, 2) is None


class TestPerformanceMatrixValidation:
    def test_empty_task_names_rejected(self):
        with pytest.raises(ValueError, match="at least one task"):
            PerformanceMatrix((), ())

    def test_duplicate_task_names_rejected(self):
        with pytest.raises(ValueError, match="unique"):
            PerformanceMatrix(("A", "A"), ((1.0, None), (2.0, 3.0)))

    @pytest.mark.parametrize("bad_name", ["", "  ", " A", 7, None])
    def test_bad_task_name_rejected(self, bad_name):
        with pytest.raises(ValueError):
            PerformanceMatrix(("B", bad_name), ((1.0, None), (2.0, 3.0)))

    def test_task_names_must_be_a_tuple(self):
        with pytest.raises(TypeError, match="tuple"):
            PerformanceMatrix(["A", "B"], ((1.0, None), (2.0, 3.0)))

    def test_rows_must_be_tuples(self):
        with pytest.raises(TypeError, match="tuple of tuples"):
            PerformanceMatrix(("A", "B"), [(1.0, None), (2.0, 3.0)])
        with pytest.raises(TypeError, match="tuple of tuples"):
            PerformanceMatrix(("A", "B"), ([1.0, None], [2.0, 3.0]))

    @pytest.mark.parametrize("bad_cell", [True, False, "0.5", [0.5], object()])
    def test_non_numeric_or_bool_cell_rejected(self, bad_cell):
        with pytest.raises(TypeError, match=r"A\(1, 2\) must be a real number"):
            PerformanceMatrix(("A", "B"), ((1.0, bad_cell), (2.0, 3.0)))

    @pytest.mark.parametrize("bad_cell", [float("nan"), float("inf"), -float("inf")])
    def test_non_finite_cell_rejected(self, bad_cell):
        with pytest.raises(ValueError, match=r"A\(2, 1\) must be finite"):
            PerformanceMatrix(("A", "B"), ((1.0, None), (bad_cell, 3.0)))

    def test_numpy_cell_is_accepted(self):
        np = pytest.importorskip("numpy")
        matrix = PerformanceMatrix(("A",), ((np.float32(0.5),),))
        assert matrix.get(1, 1) == 0.5


class TestScaledFactorValidation:
    def make_matrix(self):
        return PerformanceMatrix(("A", "B"), ((1.0, None), (2.0, 3.0)))

    @pytest.mark.parametrize("bad_factor", [float("nan"), float("inf"), -float("inf")])
    def test_non_finite_factor_rejected(self, bad_factor):
        with pytest.raises(ValueError, match="factor must be finite"):
            self.make_matrix().scaled(bad_factor)

    @pytest.mark.parametrize("bad_factor", [True, False, "1", None, [1]])
    def test_non_numeric_or_bool_factor_rejected(self, bad_factor):
        with pytest.raises(TypeError, match="factor must be a real number"):
            self.make_matrix().scaled(bad_factor)

    def test_scaling_that_overflows_is_rejected(self):
        matrix = PerformanceMatrix(("A",), ((1e308,),))
        with pytest.raises(ValueError, match="finite"):
            matrix.scaled(10.0)

    def test_valid_factors_still_work(self):
        assert self.make_matrix().scaled(1).rows == ((1.0, None), (2.0, 3.0))
        assert self.make_matrix().scaled(-1.0).get(2, 2) == -3.0
