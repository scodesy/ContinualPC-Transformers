"""Tests for the sequential runner, using fake training and evaluation so the
schedule, state carry-over and failure behavior are checked without any model."""

import pytest

from fabricpc.experiments.forgetting_benchmark.observations import (
    ObservationStore,
    Phase,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)
from fabricpc.experiments.forgetting_benchmark.runner import (
    BenchmarkRun,
    BenchmarkRunError,
    run_benchmark,
)

HIGHER = Direction.HIGHER_IS_BETTER
LOWER = Direction.LOWER_IS_BETTER
NAMES3 = ("A", "B", "C")

# The Task 1 worked example, keyed by (number of tasks trained, task scored).
# Cells with task index > tasks trained are pre-task scores, and 0 is the
# initial model, so one table covers every phase.
TASK1_SCORES = {
    (1, "A"): 0.80,
    (2, "A"): 0.75,
    (2, "B"): 0.85,
    (3, "A"): 0.60,
    (3, "B"): 0.78,
    (3, "C"): 0.90,
}
FWT_SCORES = {
    (0, "B"): 0.40,
    (0, "C"): 0.35,
    (1, "B"): 0.45,  # A(1, 2): after T1, before T2
    (2, "C"): 0.52,  # A(2, 3): after T2, before T3
}


class FakeModel:
    """The state is the tuple of tasks trained so far; scores come from a table."""

    def __init__(self, scores, fail_train_stage=None, fail_eval=None, bad_eval=None):
        self.scores = scores
        self.calls = []
        self.train_inputs = []
        self.fail_train_stage = fail_train_stage
        self.fail_eval = fail_eval  # (tasks trained, task) at which to raise
        self.bad_eval = bad_eval  # (tasks trained, task, value) to return instead

    def train(self, state, task, stage):
        self.calls.append(("train", task, stage))
        self.train_inputs.append(state)
        if stage == self.fail_train_stage:
            raise RuntimeError("boom")
        return state + (task,)

    def evaluate(self, state, task):
        key = (len(state), task)
        self.calls.append(("eval", task, len(state)))
        if key == self.fail_eval:
            raise RuntimeError("eval boom")
        if self.bad_eval is not None and key == self.bad_eval[:2]:
            return self.bad_eval[2]
        return self.scores[key]


def make_protocol(**overrides):
    kwargs = dict(
        task_names=NAMES3,
        metric_name="accuracy",
        metric_direction=HIGHER,
    )
    kwargs.update(overrides)
    return BenchmarkProtocol(**kwargs)


def run(model, protocol=None, metadata=None):
    return run_benchmark(
        protocol or make_protocol(), model.train, model.evaluate, (), metadata
    )


class TestSchedule:
    def test_without_forward_transfer_call_order(self):
        model = FakeModel(TASK1_SCORES)
        run(model)
        assert model.calls == [
            ("train", "A", 1),
            ("eval", "A", 1),
            ("train", "B", 2),
            ("eval", "A", 2),
            ("eval", "B", 2),
            ("train", "C", 3),
            ("eval", "A", 3),
            ("eval", "B", 3),
            ("eval", "C", 3),
        ]

    def test_with_forward_transfer_call_order(self):
        model = FakeModel({**TASK1_SCORES, **FWT_SCORES})
        run(model, make_protocol(measure_forward_transfer=True))
        assert model.calls == [
            ("eval", "B", 0),  # baseline B(2), initial model
            ("eval", "C", 0),  # baseline B(3), initial model
            ("train", "A", 1),
            ("eval", "A", 1),
            ("eval", "B", 1),  # before training B: A(1, 2)
            ("train", "B", 2),
            ("eval", "A", 2),
            ("eval", "B", 2),
            ("eval", "C", 2),  # before training C: A(2, 3)
            ("train", "C", 3),
            ("eval", "A", 3),
            ("eval", "B", 3),
            ("eval", "C", 3),
        ]

    def test_state_carries_from_one_task_to_the_next(self):
        model = FakeModel(TASK1_SCORES)
        result = run(model)
        assert model.train_inputs == [(), ("A",), ("A", "B")]
        assert result.final_state == ("A", "B", "C")

    def test_tasks_are_trained_in_the_declared_order(self):
        model = FakeModel(TASK1_SCORES)
        run(model, make_protocol(task_names=("A", "B", "C")))
        trained = [call[1] for call in model.calls if call[0] == "train"]
        assert trained == ["A", "B", "C"]

    def test_records_exactly_the_scheduled_cells(self):
        model = FakeModel({**TASK1_SCORES, **FWT_SCORES})
        result = run(model, make_protocol(measure_forward_transfer=True))
        recorded = {(o.phase, o.stage, o.task_name) for o in result.store.observations}
        expected = {
            (Phase.BASELINE, 0, "B"),
            (Phase.BASELINE, 0, "C"),
            (Phase.PRE_TASK, 1, "B"),
            (Phase.PRE_TASK, 2, "C"),
            (Phase.POST_TASK, 1, "A"),
            (Phase.POST_TASK, 2, "A"),
            (Phase.POST_TASK, 2, "B"),
            (Phase.POST_TASK, 3, "A"),
            (Phase.POST_TASK, 3, "B"),
            (Phase.POST_TASK, 3, "C"),
        }
        assert recorded == expected

    def test_single_task_run(self):
        model = FakeModel({(1, "A"): 0.9})
        result = run(model, make_protocol(task_names=("A",)))
        assert model.calls == [("train", "A", 1), ("eval", "A", 1)]
        assert result.metrics.final_average_performance.value == pytest.approx(0.9)
        assert not result.metrics.average_forgetting.available


class TestResults:
    def test_task1_metrics_through_the_runner(self):
        result = run(FakeModel(TASK1_SCORES))
        assert isinstance(result, BenchmarkRun)
        metrics = result.metrics
        assert [r.value for r in metrics.per_task_forgetting] == pytest.approx(
            [0.20, 0.07]
        )
        assert metrics.average_forgetting.value == pytest.approx(0.135)
        assert metrics.final_average_performance.value == pytest.approx(0.76)
        assert metrics.acc.value == pytest.approx(0.76)
        assert metrics.backward_transfer.value == pytest.approx(-0.135)
        assert not metrics.forward_transfer.available

    def test_forward_transfer_through_the_runner(self):
        model = FakeModel({**TASK1_SCORES, **FWT_SCORES})
        result = run(model, make_protocol(measure_forward_transfer=True))
        assert result.store.baseline_scores() == {"B": 0.40, "C": 0.35}
        assert result.store.pre_task_scores() == {"B": 0.45, "C": 0.52}
        assert result.metrics.forward_transfer.value == pytest.approx(0.11)

    def test_lower_is_better_metric_through_the_runner(self):
        perplexity = {
            (1, "A"): 10.0,
            (2, "A"): 12.0,
            (2, "B"): 8.0,
            (3, "A"): 15.0,
            (3, "B"): 9.0,
            (3, "C"): 7.0,
        }
        protocol = make_protocol(metric_name="perplexity", metric_direction=LOWER)
        result = run(FakeModel(perplexity), protocol)
        assert result.metrics.average_forgetting.value == pytest.approx(3.0)
        assert result.metrics.backward_transfer.value == pytest.approx(-3.0)
        assert result.metrics.final_average_performance.value == pytest.approx(31 / 3)

    def test_repeating_a_run_gives_identical_observations(self):
        first = run(FakeModel(TASK1_SCORES))
        second = run(FakeModel(TASK1_SCORES))
        assert first.store.observations == second.store.observations

    def test_run_keeps_its_protocol(self):
        protocol = make_protocol()
        result = run(FakeModel(TASK1_SCORES), protocol)
        assert result.store.protocol is protocol


class TestMetadata:
    def test_metadata_defaults_to_empty(self):
        assert run(FakeModel(TASK1_SCORES)).metadata == {}

    def test_metadata_is_kept_as_an_independent_json_copy(self):
        metadata = {"seed": 7, "lr": 0.001, "notes": ["a", "b"], "init": ("x", 1)}
        result = run(FakeModel(TASK1_SCORES), metadata=metadata)
        metadata["notes"].append("changed later")
        assert result.metadata == {
            "seed": 7,
            "lr": 0.001,
            "notes": ["a", "b"],
            "init": ["x", 1],
        }

    def test_non_json_metadata_is_rejected_before_any_training(self):
        model = FakeModel(TASK1_SCORES)
        with pytest.raises(TypeError, match="JSON-serializable"):
            run(model, metadata={"optimizer": object()})
        assert model.calls == []

    def test_nan_in_metadata_is_rejected(self):
        with pytest.raises(TypeError, match="JSON-serializable"):
            run(FakeModel(TASK1_SCORES), metadata={"loss": float("nan")})

    def test_nested_non_string_key_is_rejected_with_its_path(self):
        model = FakeModel(TASK1_SCORES)
        metadata = {"train": {"opts": {1: "x"}}}
        with pytest.raises(TypeError, match=r"metadata\['train'\]\['opts'\].*key 1"):
            run(model, metadata=metadata)
        assert model.calls == []

    @pytest.mark.parametrize("bad_key", [None, True, 1.5, (1, 2)])
    def test_other_nested_non_string_keys_are_rejected(self, bad_key):
        with pytest.raises(TypeError, match="non-string key"):
            run(FakeModel(TASK1_SCORES), metadata={"a": {bad_key: 1}})

    def test_colliding_keys_are_rejected_not_silently_merged(self):
        # json.dumps would write both as "1" and keep only one of the values.
        with pytest.raises(TypeError, match="non-string key 1"):
            run(FakeModel(TASK1_SCORES), metadata={"a": {1: "x", "1": "y"}})

    def test_nested_non_finite_numbers_are_rejected_with_their_path(self):
        with pytest.raises(TypeError, match=r"metadata\['a'\]\[1\] is inf"):
            run(FakeModel(TASK1_SCORES), metadata={"a": [1.0, float("inf")]})
        with pytest.raises(TypeError, match=r"metadata\['a'\]\['b'\] is nan"):
            run(FakeModel(TASK1_SCORES), metadata={"a": {"b": float("nan")}})

    @pytest.mark.parametrize("bad_value", [{1, 2}, b"x", object(), 1 + 2j])
    def test_nested_unsupported_types_are_rejected_with_their_path(self, bad_value):
        with pytest.raises(TypeError, match=r"metadata\['a'\]\[0\] is a"):
            run(FakeModel(TASK1_SCORES), metadata={"a": [bad_value]})

    def test_circular_references_are_rejected(self):
        loop = []
        loop.append(loop)
        with pytest.raises(TypeError, match="circular reference"):
            run(FakeModel(TASK1_SCORES), metadata={"a": loop})
        cycle = {}
        cycle["self"] = cycle
        with pytest.raises(TypeError, match="circular reference"):
            run(FakeModel(TASK1_SCORES), metadata={"a": cycle})

    def test_a_value_shared_in_two_places_is_not_a_cycle(self):
        shared = [1, 2]
        result = run(FakeModel(TASK1_SCORES), metadata={"a": shared, "b": shared})
        assert result.metadata == {"a": [1, 2], "b": [1, 2]}

    def test_nested_tuples_become_lists_and_values_are_independent_copies(self):
        metadata = {"cfg": {"sizes": (1, (2, 3)), "layers": [{"w": (4,)}]}}
        result = run(FakeModel(TASK1_SCORES), metadata=metadata)
        metadata["cfg"]["layers"][0]["w"] = "changed later"
        assert result.metadata == {
            "cfg": {"sizes": [1, [2, 3]], "layers": [{"w": [4]}]}
        }

    def test_plain_json_types_are_preserved(self):
        metadata = {"flag": True, "none": None, "n": 3, "x": 0.5, "s": "t"}
        result = run(FakeModel(TASK1_SCORES), metadata=metadata)
        assert result.metadata == metadata
        assert result.metadata["flag"] is True
        assert type(result.metadata["n"]) is int

    def test_numpy_floats_are_converted_to_plain_floats(self):
        np = pytest.importorskip("numpy")
        result = run(FakeModel(TASK1_SCORES), metadata={"lr": np.float64(0.001)})
        assert type(result.metadata["lr"]) is float

    def test_non_string_metadata_keys_rejected(self):
        with pytest.raises(TypeError, match="keys must be strings"):
            run(FakeModel(TASK1_SCORES), metadata={1: "x"})

    def test_metadata_must_be_a_mapping(self):
        with pytest.raises(TypeError, match="must be a dict"):
            run(FakeModel(TASK1_SCORES), metadata=["seed", 7])


class TestInputValidation:
    def test_protocol_must_be_a_protocol(self):
        model = FakeModel(TASK1_SCORES)
        with pytest.raises(TypeError, match="BenchmarkProtocol"):
            run_benchmark({"task_names": NAMES3}, model.train, model.evaluate, ())

    def test_train_and_eval_must_be_callable(self):
        model = FakeModel(TASK1_SCORES)
        with pytest.raises(TypeError, match="callable"):
            run_benchmark(make_protocol(), "train", model.evaluate, ())
        with pytest.raises(TypeError, match="callable"):
            run_benchmark(make_protocol(), model.train, None, ())


class TestFailures:
    def test_training_failure_names_the_stage_and_task(self):
        model = FakeModel(TASK1_SCORES, fail_train_stage=2)
        with pytest.raises(BenchmarkRunError) as info:
            run(model)
        error = info.value
        assert (error.stage, error.task_name, error.phase) == (2, "B", "training")
        assert "boom" in str(error)
        assert isinstance(error.__cause__, RuntimeError)

    def test_partial_observations_are_kept_for_inspection(self):
        model = FakeModel(TASK1_SCORES, fail_train_stage=2)
        with pytest.raises(BenchmarkRunError) as info:
            run(model)
        partial = info.value.partial_store
        assert isinstance(partial, ObservationStore)
        assert partial.performance_matrix().get(1, 1) == 0.80
        assert len(partial) == 1
        assert "1 observations" in str(info.value)

    def test_training_that_returns_none_is_an_error(self):
        model = FakeModel(TASK1_SCORES)
        with pytest.raises(BenchmarkRunError, match="returned None") as info:
            run_benchmark(make_protocol(), lambda s, t, i: None, model.evaluate, ())
        assert info.value.phase == "training"

    def test_post_task_evaluation_failure(self):
        model = FakeModel(TASK1_SCORES, fail_eval=(3, "B"))
        with pytest.raises(BenchmarkRunError) as info:
            run(model)
        error = info.value
        assert (error.stage, error.task_name, error.phase) == (3, "B", "post_task")
        partial = error.partial_store.performance_matrix()
        assert partial.get(3, 1) == 0.60  # scored before the failure
        assert partial.get(3, 2) is None  # the failing cell is not recorded

    def test_baseline_failure_happens_before_any_training(self):
        model = FakeModel({**TASK1_SCORES, **FWT_SCORES}, fail_eval=(0, "B"))
        with pytest.raises(BenchmarkRunError) as info:
            run(model, make_protocol(measure_forward_transfer=True))
        assert (info.value.stage, info.value.phase) == (0, "baseline")
        assert not any(call[0] == "train" for call in model.calls)

    def test_pre_task_failure(self):
        model = FakeModel({**TASK1_SCORES, **FWT_SCORES}, fail_eval=(2, "C"))
        with pytest.raises(BenchmarkRunError) as info:
            run(model, make_protocol(measure_forward_transfer=True))
        error = info.value
        assert (error.stage, error.task_name, error.phase) == (3, "C", "pre_task")

    def test_nan_score_stops_the_run_and_is_not_recorded(self):
        model = FakeModel(TASK1_SCORES, bad_eval=(2, "B", float("nan")))
        with pytest.raises(BenchmarkRunError, match="finite") as info:
            run(model)
        assert isinstance(info.value.__cause__, ValueError)
        assert info.value.partial_store.performance_matrix().get(2, 2) is None

    def test_non_numeric_score_stops_the_run(self):
        model = FakeModel(TASK1_SCORES, bad_eval=(1, "A", "0.8"))
        with pytest.raises(BenchmarkRunError) as info:
            run(model)
        assert isinstance(info.value.__cause__, TypeError)

    def test_keyboard_interrupt_is_not_swallowed(self):
        def interrupted_train(state, task, stage):
            raise KeyboardInterrupt

        model = FakeModel(TASK1_SCORES)
        with pytest.raises(KeyboardInterrupt):
            run_benchmark(make_protocol(), interrupted_train, model.evaluate, ())

        def interrupted_eval(state, task):
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            run_benchmark(make_protocol(), model.train, interrupted_eval, ())
