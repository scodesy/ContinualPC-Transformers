"""Tests for the forgetting-benchmark protocol: validation and the fixed
evaluation schedule."""

import dataclasses

import pytest

from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)


def make_protocol(**overrides):
    kwargs = dict(
        task_names=("A", "B", "C"),
        metric_name="accuracy",
        metric_direction=Direction.HIGHER_IS_BETTER,
    )
    kwargs.update(overrides)
    return BenchmarkProtocol(**kwargs)


class TestDirection:
    def test_signs(self):
        assert Direction.HIGHER_IS_BETTER.sign == 1
        assert Direction.LOWER_IS_BETTER.sign == -1

    def test_values_round_trip(self):
        assert Direction("higher_is_better") is Direction.HIGHER_IS_BETTER
        assert Direction("lower_is_better") is Direction.LOWER_IS_BETTER


class TestValidation:
    def test_valid_protocol_defaults(self):
        protocol = make_protocol()
        assert protocol.num_tasks == 3
        assert protocol.measure_forward_transfer is False
        assert protocol.optimizer_state_policy == "reset_each_task"

    def test_single_task_is_allowed(self):
        assert make_protocol(task_names=("A",)).num_tasks == 1

    def test_empty_task_sequence_rejected(self):
        with pytest.raises(ValueError, match="at least one task"):
            make_protocol(task_names=())

    def test_list_instead_of_tuple_rejected(self):
        with pytest.raises(TypeError, match="tuple"):
            make_protocol(task_names=["A", "B"])

    def test_duplicate_task_names_rejected(self):
        with pytest.raises(ValueError, match="duplicated.*'B'"):
            make_protocol(task_names=("A", "B", "B"))

    @pytest.mark.parametrize("bad_name", ["", "   ", 7, None])
    def test_bad_task_name_rejected(self, bad_name):
        with pytest.raises(ValueError, match="non-empty strings"):
            make_protocol(task_names=("A", bad_name))

    def test_task_name_with_surrounding_whitespace_rejected(self):
        with pytest.raises(ValueError, match="whitespace"):
            make_protocol(task_names=("A", " B"))

    @pytest.mark.parametrize("bad_metric", ["", "  ", None])
    def test_bad_metric_name_rejected(self, bad_metric):
        with pytest.raises(ValueError, match="metric_name"):
            make_protocol(metric_name=bad_metric)

    @pytest.mark.parametrize("bad_metric", [" accuracy", "accuracy ", " accuracy "])
    def test_metric_name_with_surrounding_whitespace_rejected(self, bad_metric):
        with pytest.raises(ValueError, match="whitespace"):
            make_protocol(metric_name=bad_metric)

    @pytest.mark.parametrize("bad_flag", ["false", "true", "", 1, 0, None])
    def test_non_bool_forward_transfer_flag_rejected(self, bad_flag):
        with pytest.raises(TypeError, match="measure_forward_transfer"):
            make_protocol(measure_forward_transfer=bad_flag)

    def test_string_direction_rejected(self):
        with pytest.raises(TypeError, match="Direction"):
            make_protocol(metric_direction="higher_is_better")

    def test_carry_optimizer_policy_rejected_with_reason(self):
        with pytest.raises(ValueError, match="not supported"):
            make_protocol(optimizer_state_policy="carry_across_tasks")

    def test_unknown_optimizer_policy_rejected(self):
        with pytest.raises(ValueError, match="Unknown optimizer_state_policy"):
            make_protocol(optimizer_state_policy="sometimes")

    def test_protocol_is_immutable(self):
        protocol = make_protocol()
        with pytest.raises(dataclasses.FrozenInstanceError):
            protocol.metric_name = "f1"


class TestScheduleWithoutForwardTransfer:
    def test_post_task_evaluation_covers_tasks_learned_so_far(self):
        protocol = make_protocol()
        assert protocol.tasks_evaluated_after(1) == ("A",)
        assert protocol.tasks_evaluated_after(2) == ("A", "B")
        assert protocol.tasks_evaluated_after(3) == ("A", "B", "C")

    def test_matrix_is_lower_triangular(self):
        protocol = make_protocol(task_names=("A", "B", "C", "D"))
        names = list(protocol.task_names)
        for stage in range(1, protocol.num_tasks + 1):
            columns = [
                names.index(n) + 1 for n in protocol.tasks_evaluated_after(stage)
            ]
            assert columns == list(range(1, stage + 1))

    def test_no_future_or_baseline_evaluation(self):
        protocol = make_protocol()
        assert protocol.baseline_tasks == ()
        for stage in (1, 2, 3):
            assert protocol.tasks_evaluated_before(stage) == ()


class TestScheduleWithForwardTransfer:
    def test_future_task_scored_right_before_it_is_trained(self):
        protocol = make_protocol(measure_forward_transfer=True)
        assert protocol.tasks_evaluated_before(1) == ()
        assert protocol.tasks_evaluated_before(2) == ("B",)
        assert protocol.tasks_evaluated_before(3) == ("C",)

    def test_baseline_covers_every_task_except_the_first(self):
        protocol = make_protocol(measure_forward_transfer=True)
        assert protocol.baseline_tasks == ("B", "C")

    def test_post_task_evaluation_is_unchanged(self):
        protocol = make_protocol(measure_forward_transfer=True)
        assert protocol.tasks_evaluated_after(2) == ("A", "B")

    def test_single_task_has_nothing_to_transfer_to(self):
        protocol = make_protocol(task_names=("A",), measure_forward_transfer=True)
        assert protocol.baseline_tasks == ()
        assert protocol.tasks_evaluated_before(1) == ()


class TestStageBounds:
    @pytest.mark.parametrize("stage", [0, 4, -1])
    def test_out_of_range_stage_rejected(self, stage):
        protocol = make_protocol()
        with pytest.raises(ValueError, match="between 1 and 3"):
            protocol.tasks_evaluated_after(stage)
        with pytest.raises(ValueError, match="between 1 and 3"):
            protocol.tasks_evaluated_before(stage)


class TestStageType:
    @pytest.mark.parametrize("bad_stage", [True, False, 1.5, 2.0, "1", None])
    def test_non_int_stage_rejected(self, bad_stage):
        protocol = make_protocol(measure_forward_transfer=True)
        with pytest.raises(TypeError, match="stage must be an int"):
            protocol.tasks_evaluated_after(bad_stage)
        with pytest.raises(TypeError, match="stage must be an int"):
            protocol.tasks_evaluated_before(bad_stage)


def test_to_dict_records_the_protocol():
    protocol = make_protocol(
        metric_name="perplexity",
        metric_direction=Direction.LOWER_IS_BETTER,
        measure_forward_transfer=True,
    )
    assert protocol.to_dict() == {
        "task_names": ["A", "B", "C"],
        "num_tasks": 3,
        "metric_name": "perplexity",
        "metric_direction": "lower_is_better",
        "measure_forward_transfer": True,
        "optimizer_state_policy": "reset_each_task",
    }
