"""Tests for the observation contract: serialization and the reload round trip."""

import copy
import json

import pytest

from fabricpc.experiments.forgetting_benchmark.observations import (
    OBSERVATION_SCHEMA_VERSION,
    Observation,
    ObservationStore,
    Phase,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)

POST = Phase.POST_TASK
PRE = Phase.PRE_TASK
BASE = Phase.BASELINE


def make_protocol(**overrides):
    kwargs = dict(
        task_names=("A", "B", "C"),
        metric_name="accuracy",
        metric_direction=Direction.HIGHER_IS_BETTER,
    )
    kwargs.update(overrides)
    return BenchmarkProtocol(**kwargs)


def make_full_store(**overrides):
    """A store holding every scheduled cell, each with a distinct value."""
    protocol = make_protocol(**overrides)
    store = ObservationStore(protocol)
    value = 0.1
    for name in protocol.baseline_tasks:
        store.record(BASE, 0, name, value)
        value += 0.0173
    for stage in range(1, protocol.num_tasks + 1):
        if stage < protocol.num_tasks:
            for name in protocol.tasks_evaluated_before(stage + 1):
                store.record(PRE, stage, name, value)
                value += 0.0173
        for name in protocol.tasks_evaluated_after(stage):
            store.record(POST, stage, name, value)
            value += 0.0173
    return store


def through_json(data):
    return json.loads(json.dumps(data))


class TestProtocolRoundTrip:
    @pytest.mark.parametrize(
        "overrides",
        [
            {},
            {
                "metric_name": "perplexity",
                "metric_direction": Direction.LOWER_IS_BETTER,
                "measure_forward_transfer": True,
            },
            {"task_names": ("only",)},
        ],
    )
    def test_round_trip_through_json(self, overrides):
        protocol = make_protocol(**overrides)
        assert BenchmarkProtocol.from_dict(through_json(protocol.to_dict())) == protocol

    def test_task_names_come_back_as_a_tuple(self):
        loaded = BenchmarkProtocol.from_dict(through_json(make_protocol().to_dict()))
        assert loaded.task_names == ("A", "B", "C")

    def test_not_a_dict_rejected(self):
        with pytest.raises(TypeError, match="must be a dict"):
            BenchmarkProtocol.from_dict([("task_names", ("A",))])

    def test_missing_and_unexpected_keys_rejected(self):
        data = make_protocol().to_dict()
        del data["metric_name"]
        data["extra"] = 1
        with pytest.raises(
            ValueError, match="missing .*metric_name.*unexpected .*extra"
        ):
            BenchmarkProtocol.from_dict(data)

    def test_unknown_direction_rejected(self):
        data = make_protocol().to_dict()
        data["metric_direction"] = "bigger"
        with pytest.raises(ValueError, match="Unknown metric_direction"):
            BenchmarkProtocol.from_dict(data)

    def test_num_tasks_must_agree_with_task_names(self):
        data = make_protocol().to_dict()
        data["num_tasks"] = 5
        with pytest.raises(ValueError, match="num_tasks"):
            BenchmarkProtocol.from_dict(data)

    def test_task_names_must_be_a_list(self):
        data = make_protocol().to_dict()
        data["task_names"] = "ABC"
        with pytest.raises(TypeError, match="task_names must be a list"):
            BenchmarkProtocol.from_dict(data)

    def test_invalid_values_are_caught_by_the_normal_validation(self):
        data = make_protocol().to_dict()
        data["measure_forward_transfer"] = "false"
        with pytest.raises(TypeError, match="measure_forward_transfer"):
            BenchmarkProtocol.from_dict(data)
        data = make_protocol().to_dict()
        data["optimizer_state_policy"] = "carry_across_tasks"
        with pytest.raises(ValueError, match="not supported"):
            BenchmarkProtocol.from_dict(data)


class TestObservationRoundTrip:
    def test_to_dict_has_exactly_the_contract_fields(self):
        assert Observation(POST, 2, "B", 0.85).to_dict() == {
            "phase": "post_task",
            "stage": 2,
            "task_name": "B",
            "value": 0.85,
        }

    @pytest.mark.parametrize("phase", list(Phase))
    def test_round_trip_through_json(self, phase):
        observation = Observation(phase, 1, "B", 0.1 + 0.2)
        loaded = Observation.from_dict(through_json(observation.to_dict()))
        assert loaded == observation
        assert loaded.value == 0.1 + 0.2  # exact, not approximately equal

    def test_integer_value_is_accepted_and_becomes_float(self):
        data = {"phase": "post_task", "stage": 1, "task_name": "A", "value": 1}
        loaded = Observation.from_dict(data)
        assert loaded.value == 1.0 and isinstance(loaded.value, float)

    def test_missing_and_unexpected_keys_rejected(self):
        data = {"phase": "post_task", "stage": 1, "task_name": "A", "metric": "acc"}
        with pytest.raises(ValueError, match="missing .*value.*unexpected .*metric"):
            Observation.from_dict(data)

    def test_unknown_phase_rejected(self):
        data = {"phase": "during", "stage": 1, "task_name": "A", "value": 0.5}
        with pytest.raises(ValueError, match="Unknown phase 'during'"):
            Observation.from_dict(data)

    @pytest.mark.parametrize("bad_value", ["0.5", None, True])
    def test_non_numeric_value_rejected(self, bad_value):
        data = {"phase": "post_task", "stage": 1, "task_name": "A", "value": bad_value}
        with pytest.raises(TypeError, match="real number"):
            Observation.from_dict(data)

    @pytest.mark.parametrize("bad_value", [float("nan"), float("inf")])
    def test_non_finite_value_rejected(self, bad_value):
        data = {"phase": "post_task", "stage": 1, "task_name": "A", "value": bad_value}
        with pytest.raises(ValueError, match="finite"):
            Observation.from_dict(data)

    def test_bad_stage_rejected(self):
        data = {"phase": "post_task", "stage": True, "task_name": "A", "value": 0.5}
        with pytest.raises(TypeError, match="stage must be an int"):
            Observation.from_dict(data)


class TestStoreRoundTrip:
    @pytest.mark.parametrize("forward_transfer", [False, True])
    def test_full_store_survives_json(self, forward_transfer):
        store = make_full_store(measure_forward_transfer=forward_transfer)
        loaded = ObservationStore.from_dict(through_json(store.to_dict()))
        assert loaded.protocol == store.protocol
        assert loaded.observations == store.observations  # same data, same order
        assert loaded.performance_matrix() == store.performance_matrix()
        assert loaded.baseline_scores() == store.baseline_scores()
        assert loaded.pre_task_scores() == store.pre_task_scores()

    def test_lower_is_better_protocol_survives_json(self):
        store = make_full_store(
            metric_name="perplexity", metric_direction=Direction.LOWER_IS_BETTER
        )
        loaded = ObservationStore.from_dict(through_json(store.to_dict()))
        assert loaded.protocol.metric_direction is Direction.LOWER_IS_BETTER
        assert loaded.protocol.metric_direction.sign == -1

    def test_floats_round_trip_exactly(self):
        store = ObservationStore(make_protocol())
        store.record(POST, 1, "A", 0.1 + 0.2)
        loaded = ObservationStore.from_dict(through_json(store.to_dict()))
        assert loaded.get(POST, 1, "A") == 0.1 + 0.2

    def test_unmeasured_cells_stay_absent_and_missing_after_reload(self):
        store = ObservationStore(make_protocol())
        store.record(POST, 1, "A", 0.8)
        store.record(POST, 2, "B", 0.85)  # (2, A) and all of stage 3 unmeasured
        data = store.to_dict()
        assert len(data["observations"]) == 2
        assert all(o["value"] is not None for o in data["observations"])
        matrix = ObservationStore.from_dict(through_json(data)).performance_matrix()
        assert matrix.get(2, 1) is None
        assert matrix.get(3, 3) is None

    def test_empty_store_round_trips(self):
        store = ObservationStore(make_protocol())
        loaded = ObservationStore.from_dict(through_json(store.to_dict()))
        assert len(loaded) == 0

    def test_serialized_form_carries_the_schema_version(self):
        data = ObservationStore(make_protocol()).to_dict()
        assert data["schema_version"] == OBSERVATION_SCHEMA_VERSION == 1
        assert set(data) == {"schema_version", "protocol", "observations"}

    def test_from_dict_does_not_modify_its_input(self):
        data = through_json(make_full_store(measure_forward_transfer=True).to_dict())
        snapshot = copy.deepcopy(data)
        ObservationStore.from_dict(data)
        assert data == snapshot


class TestStoreLoadingRejectsBadData:
    def good(self):
        return through_json(make_full_store().to_dict())

    @pytest.mark.parametrize("bad_version", [0, 2, "1", 1.0, True, None])
    def test_unknown_schema_version_rejected(self, bad_version):
        data = self.good()
        data["schema_version"] = bad_version
        with pytest.raises(ValueError, match="Unsupported schema_version"):
            ObservationStore.from_dict(data)

    def test_missing_and_unexpected_keys_rejected(self):
        data = self.good()
        del data["protocol"]
        data["notes"] = "hand edited"
        with pytest.raises(ValueError, match="missing .*protocol.*unexpected .*notes"):
            ObservationStore.from_dict(data)

    def test_not_a_dict_rejected(self):
        with pytest.raises(TypeError, match="must be a dict"):
            ObservationStore.from_dict("not json data")

    def test_observations_must_be_a_list(self):
        data = self.good()
        data["observations"] = {"phase": "post_task"}
        with pytest.raises(TypeError, match="list of dicts"):
            ObservationStore.from_dict(data)

    def test_unscheduled_observation_in_the_file_rejected(self):
        data = self.good()
        data["observations"].append(
            {"phase": "post_task", "stage": 1, "task_name": "B", "value": 0.5}
        )
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            ObservationStore.from_dict(data)

    def test_conflicting_duplicate_in_the_file_rejected(self):
        data = self.good()
        first = copy.deepcopy(data["observations"][0])
        first["value"] = first["value"] + 0.25
        data["observations"].append(first)
        with pytest.raises(ValueError, match="conflicting duplicate"):
            ObservationStore.from_dict(data)

    def test_identical_duplicate_in_the_file_is_harmless(self):
        data = self.good()
        data["observations"].append(copy.deepcopy(data["observations"][0]))
        assert len(ObservationStore.from_dict(data)) == len(self.good()["observations"])

    def test_invalid_observation_entry_rejected(self):
        data = self.good()
        data["observations"][0]["value"] = "0.5"
        with pytest.raises(TypeError, match="real number"):
            ObservationStore.from_dict(data)


class TestConsumersCanUseThePublicApiAlone:
    def test_public_observations_are_enough_to_rebuild_the_store(self):
        store = make_full_store(measure_forward_transfer=True)
        rebuilt = ObservationStore.from_observations(store.protocol, store.observations)
        assert rebuilt.observations == store.observations
        assert rebuilt.performance_matrix() == store.performance_matrix()

    def test_from_observations_applies_every_rule(self):
        with pytest.raises(ValueError, match="not part of the evaluation schedule"):
            ObservationStore.from_observations(
                make_protocol(), [Observation(POST, 1, "B", 0.5)]
            )
        with pytest.raises(TypeError, match="expected Observation"):
            ObservationStore.from_observations(make_protocol(), [{"value": 0.5}])
