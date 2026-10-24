"""Tests for the autoregressive adapter, using injected fake training and
evaluation functions so no model or dataset is needed."""

import inspect
import json
import sys
import types
import zlib

import pytest

from fabricpc.experiments.forgetting_benchmark.adapters import (
    AutoregressiveAdapter,
    TaskData,
    run_autoregressive_benchmark,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
)
from fabricpc.experiments.forgetting_benchmark.runner import BenchmarkRunError

HIGHER = Direction.HIGHER_IS_BETTER
LOWER = Direction.LOWER_IS_BETTER
STRUCTURE = object()
OPTIMIZER = object()

PERPLEXITY = {
    (1, "A"): 10.0,
    (2, "A"): 12.0,
    (2, "B"): 8.0,
    (3, "A"): 15.0,
    (3, "B"): 9.0,
    (3, "C"): 7.0,
}


class FakeLoader:
    def __init__(self, name, **attrs):
        self.name = name
        for key, value in attrs.items():
            setattr(self, key, value)


class SizedLoader(FakeLoader):
    """A loader that knows how many batches it yields, like the real ones."""

    def __init__(self, name, num_batches):
        super().__init__(name)
        self.num_batches = num_batches

    def __len__(self):
        return self.num_batches


def fake_fold_in(key, n):
    return f"{key}/{n}"


def task_id(name):
    """The integer the adapter derives from a task name (31-bit CRC32)."""
    return zlib.crc32(name.encode("utf-8")) & 0x7FFFFFFF


def trained_count(params):
    """How many tasks have been trained, counted from the fake parameters."""
    return sum(1 for p in params if isinstance(p, str) and p.endswith("-train"))


class FalsyCallable:
    """A callable whose truth value is False, like an object with __len__ == 0."""

    def __init__(self, fn):
        self._fn = fn

    def __call__(self, *args, **kwargs):
        return self._fn(*args, **kwargs)

    def __bool__(self):
        return False


class Spy:
    """Stands in for train_autoregressive / evaluate_autoregressive."""

    def __init__(self, table=None):
        self.table = table
        self.train_calls = []
        self.train_returns = []
        self.eval_calls = []
        self.metrics = {
            "loss": 1.5,
            "perplexity": 4.0,
            "accuracy": 0.5,
            "num_batches": 4,
        }

    def train_fn(
        self, params, structure, loader, optimizer, config, rng_key, verbose=True
    ):
        self.train_calls.append(
            dict(
                params=params,
                structure=structure,
                loader=loader,
                optimizer=optimizer,
                config=dict(config),
                key=rng_key,
                verbose=verbose,
            )
        )
        config["mutated_by_train_fn"] = True
        trained = params + (loader.name,)
        self.train_returns.append(trained)
        return trained, [[0.1]], []

    def eval_fn(self, params, structure, loader, config, rng_key, debug=False):
        self.eval_calls.append(
            dict(
                params=params,
                structure=structure,
                loader=loader,
                config=dict(config),
                key=rng_key,
            )
        )
        if self.table is not None:
            return {"perplexity": self.table[(trained_count(params), loader.name)]}
        return dict(self.metrics)


def make_tasks(names=("A", "B", "C"), **eval_attrs):
    return {
        name: TaskData(
            train_loader=FakeLoader(f"{name}-train"),
            eval_loader=FakeLoader(name, **eval_attrs),
        )
        for name in names
    }


def make_adapter(spy=None, tasks=None, **overrides):
    spy = Spy() if spy is None else spy
    kwargs = dict(
        structure=STRUCTURE,
        optimizer=OPTIMIZER,
        tasks=make_tasks() if tasks is None else tasks,
        train_config={"num_epochs": 2, "use_causal_mask": True},
        metric_key="perplexity",
        rng_key="base",
        train_fn=spy.train_fn,
        eval_fn=spy.eval_fn,
        fold_in=fake_fold_in,
    )
    kwargs.update(overrides)
    return AutoregressiveAdapter(**kwargs), spy


class TestTrain:
    def test_passes_the_tasks_data_and_returns_only_the_trained_params(self):
        tasks = make_tasks()
        adapter, spy = make_adapter(tasks=tasks)
        result = adapter.train(("start",), "B", 2)
        call = spy.train_calls[0]
        assert result == ("start", "B-train")
        assert call["params"] == ("start",)
        assert call["structure"] is STRUCTURE
        assert call["loader"] is tasks["B"].train_loader
        assert call["optimizer"] is OPTIMIZER
        assert call["config"]["num_epochs"] == 2
        assert call["verbose"] is False

    def test_the_callers_config_is_not_modified(self):
        train_config = {"num_epochs": 2}
        adapter, spy = make_adapter(train_config=train_config)
        adapter.train((), "A", 1)
        assert train_config == {"num_epochs": 2}

    def test_each_stage_uses_its_own_reproducible_key(self):
        adapter, spy = make_adapter()
        adapter.train((), "A", 1)
        adapter.train((), "B", 2)
        adapter.train((), "A", 1)
        keys = [call["key"] for call in spy.train_calls]
        assert keys == ["base/0/1", "base/0/2", "base/0/1"]

    def test_verbose_is_passed_through(self):
        adapter, spy = make_adapter(verbose=True)
        adapter.train((), "A", 1)
        assert spy.train_calls[0]["verbose"] is True

    def test_unknown_task_rejected(self):
        adapter, _ = make_adapter()
        with pytest.raises(ValueError, match="unknown task 'Z'"):
            adapter.train((), "Z", 1)


class TestEvaluate:
    def test_passes_the_tasks_fixed_eval_loader_and_returns_the_metric(self):
        tasks = make_tasks()
        adapter, spy = make_adapter(tasks=tasks)
        value = adapter.evaluate(("A",), "B")
        call = spy.eval_calls[0]
        assert value == 4.0
        assert call["loader"] is tasks["B"].eval_loader
        assert call["structure"] is STRUCTURE
        assert call["params"] == ("A",)

    def test_a_task_always_gets_the_same_key_whatever_the_stage(self):
        adapter, spy = make_adapter()
        adapter.evaluate(("A",), "A")
        adapter.evaluate(("A", "B"), "A")
        adapter.evaluate(("A", "B"), "B")
        keys = [call["key"] for call in spy.eval_calls]
        assert keys == [
            f"base/1/{task_id('A')}",
            f"base/1/{task_id('A')}",
            f"base/1/{task_id('B')}",
        ]

    def test_a_tasks_key_does_not_depend_on_task_order_or_other_tasks(self):
        first, spy_first = make_adapter(tasks=make_tasks(("A", "B", "C")))
        second, spy_second = make_adapter(tasks=make_tasks(("C", "A")))
        first.evaluate((), "A")
        second.evaluate((), "A")
        assert spy_first.eval_calls[0]["key"] == spy_second.eval_calls[0]["key"]

    def test_different_tasks_get_different_keys(self):
        assert len({task_id(name) for name in ("A", "B", "C", "D", "E")}) == 5

    def test_default_eval_config_follows_the_training_causal_mask(self):
        adapter, spy = make_adapter()
        adapter.evaluate((), "A")
        assert spy.eval_calls[0]["config"] == {"use_causal_mask": True}
        adapter, spy = make_adapter(
            train_config={"num_epochs": 1, "use_causal_mask": False}
        )
        adapter.evaluate((), "A")
        assert spy.eval_calls[0]["config"] == {"use_causal_mask": False}

    def test_default_eval_config_when_training_config_has_no_mask(self):
        adapter, spy = make_adapter(train_config={"num_epochs": 1})
        adapter.evaluate((), "A")
        assert spy.eval_calls[0]["config"] == {"use_causal_mask": True}

    def test_explicit_eval_config_is_used(self):
        adapter, spy = make_adapter(eval_config={"use_causal_mask": False, "x": 1})
        adapter.evaluate((), "A")
        assert spy.eval_calls[0]["config"] == {"use_causal_mask": False, "x": 1}

    def test_the_metric_key_picks_the_right_entry(self):
        adapter, _ = make_adapter(metric_key="accuracy")
        assert adapter.evaluate((), "A") == 0.5
        adapter, _ = make_adapter(metric_key="loss")
        assert adapter.evaluate((), "A") == 1.5

    def test_missing_metric_key_lists_the_available_ones(self):
        adapter, _ = make_adapter(metric_key="f1")
        with pytest.raises(ValueError, match="no metric 'f1'.*accuracy.*loss"):
            adapter.evaluate((), "A")

    def test_unknown_task_rejected(self):
        adapter, _ = make_adapter()
        with pytest.raises(ValueError, match="unknown task 'Z'"):
            adapter.evaluate((), "Z")

    def test_an_evaluation_that_processed_no_batches_is_rejected(self):
        # evaluate_autoregressive reports loss 0 / perplexity 1.0 in this case.
        spy = Spy()
        spy.metrics.update(loss=0.0, perplexity=1.0, accuracy=0.0, num_batches=0)
        adapter, _ = make_adapter(spy=spy)
        with pytest.raises(ValueError, match="task 'A' processed no batches"):
            adapter.evaluate((), "A")

    def test_an_evaluation_with_batches_or_without_the_count_is_accepted(self):
        adapter, _ = make_adapter()
        assert adapter.evaluate((), "A") == 4.0
        spy = Spy()
        del spy.metrics["num_batches"]
        adapter, _ = make_adapter(spy=spy)
        assert adapter.evaluate((), "A") == 4.0

    def test_a_numpy_scalar_metric_becomes_a_plain_float(self):
        np = pytest.importorskip("numpy")
        spy = Spy()
        spy.metrics["perplexity"] = np.float32(0.5)
        adapter, _ = make_adapter(spy=spy)
        value = adapter.evaluate((), "A")
        assert type(value) is float and value == 0.5

    def test_a_zero_dimensional_array_metric_becomes_a_plain_float(self):
        np = pytest.importorskip("numpy")
        spy = Spy()
        spy.metrics["perplexity"] = np.array(0.25)
        adapter, _ = make_adapter(spy=spy)
        value = adapter.evaluate((), "A")
        assert type(value) is float and value == 0.25

    def test_a_jax_scalar_metric_becomes_a_plain_float(self):
        jnp = pytest.importorskip("jax.numpy")
        spy = Spy()
        spy.metrics["perplexity"] = jnp.float32(0.5)
        adapter, _ = make_adapter(spy=spy)
        value = adapter.evaluate((), "A")
        assert type(value) is float and value == 0.5

    def test_a_non_scalar_metric_is_rejected(self):
        np = pytest.importorskip("numpy")
        spy = Spy()
        spy.metrics["perplexity"] = np.array([1.0, 2.0])
        adapter, _ = make_adapter(spy=spy)
        with pytest.raises(ValueError, match=r"single number.*shape \(2,\)"):
            adapter.evaluate((), "A")


class TestConstruction:
    def test_shuffling_eval_loader_rejected(self):
        with pytest.raises(ValueError, match="task 'A'.*shuffles"):
            make_adapter(tasks=make_tasks(("A",), shuffle=True))

    def test_non_shuffling_or_unmarked_eval_loader_accepted(self):
        make_adapter(tasks=make_tasks(("A",), shuffle=False))
        make_adapter(tasks=make_tasks(("A",)))

    @pytest.mark.parametrize("role", ["train", "eval"])
    def test_a_loader_with_no_batches_is_rejected_before_any_training(self, role):
        empty, fine = SizedLoader("empty", 0), SizedLoader("fine", 3)
        data = TaskData(
            empty if role == "train" else fine, empty if role == "eval" else fine
        )
        spy = Spy()
        with pytest.raises(ValueError, match=r"task 'A' has no batches"):
            make_adapter(spy=spy, tasks={"A": data})
        assert spy.train_calls == []

    def test_the_error_names_the_loader_role(self):
        with pytest.raises(ValueError, match="training loader"):
            make_adapter(
                tasks={"A": TaskData(SizedLoader("t", 0), SizedLoader("e", 2))}
            )
        with pytest.raises(ValueError, match="evaluation loader"):
            make_adapter(
                tasks={"A": TaskData(SizedLoader("t", 2), SizedLoader("e", 0))}
            )

    def test_loaders_with_batches_or_without_a_length_are_accepted(self):
        make_adapter(tasks={"A": TaskData(SizedLoader("t", 5), SizedLoader("e", 1))})
        make_adapter(tasks={"A": TaskData(FakeLoader("t"), FakeLoader("e"))})

    def test_shuffling_train_loader_is_fine(self):
        tasks = {
            "A": TaskData(FakeLoader("A-train", shuffle=True), FakeLoader("A")),
        }
        make_adapter(tasks=tasks)

    def test_tasks_must_be_a_non_empty_mapping_of_task_data(self):
        with pytest.raises(ValueError, match="non-empty mapping"):
            make_adapter(tasks={})
        with pytest.raises(TypeError, match="TaskData"):
            make_adapter(tasks={"A": ("train", "eval")})
        with pytest.raises(ValueError, match="non-empty strings"):
            make_adapter(tasks={"": TaskData(FakeLoader("t"), FakeLoader("e"))})

    def test_train_config_needs_num_epochs(self):
        with pytest.raises(ValueError, match="num_epochs"):
            make_adapter(train_config={"use_causal_mask": True})

    def test_metric_key_must_be_a_non_empty_string(self):
        with pytest.raises(ValueError, match="metric_key"):
            make_adapter(metric_key="")

    def test_eval_config_must_be_a_mapping(self):
        with pytest.raises(TypeError, match="eval_config"):
            make_adapter(eval_config="causal")

    def test_task_names_in_order(self):
        adapter, _ = make_adapter(tasks=make_tasks(("X", "Y")))
        assert adapter.task_names == ("X", "Y")
        assert adapter.metric_key == "perplexity"

    def test_require_tasks(self):
        adapter, _ = make_adapter()
        adapter.require_tasks(("A", "B"))
        with pytest.raises(ValueError, match=r"no data for tasks \['Q', 'R'\]"):
            adapter.require_tasks(("A", "Q", "R"))

    def test_describe_is_json_friendly(self):
        adapter, _ = make_adapter()
        description = json.loads(json.dumps(adapter.describe()))
        assert description == {
            "adapter": "autoregressive",
            "metric_key": "perplexity",
            "task_names": ["A", "B", "C"],
            "train_config": {"num_epochs": 2, "use_causal_mask": True},
            "eval_config": {"use_causal_mask": True},
            "verbose": False,
            "optimizer_state_policy": "reset_each_task",
        }


class TestCallsMatchFabricpcSignatures:
    """The adapter's calls must fit the real function signatures.

    These run only where FabricPC's training module can be imported. The fake
    functions are wrapped so each call is first bound to the real signature,
    which fails if an argument is missing, extra or in the wrong place.
    """

    TRAIN_PARAMS = ["params", "structure", "train_loader", "optimizer", "config"]
    EVAL_PARAMS = ["params", "structure", "test_loader", "config", "rng_key"]

    def real_module(self):
        return pytest.importorskip("fabricpc.training.train_autoregressive")

    def test_the_positional_order_the_adapter_relies_on_is_still_the_real_one(self):
        module = self.real_module()
        train_names = list(inspect.signature(module.train_autoregressive).parameters)
        eval_names = list(inspect.signature(module.evaluate_autoregressive).parameters)
        assert train_names[:6] == self.TRAIN_PARAMS + ["rng_key"]
        assert "verbose" in train_names
        assert eval_names[:5] == self.EVAL_PARAMS

    def test_train_and_evaluate_calls_bind_to_the_real_signatures(self):
        module = self.real_module()
        spy = Spy()
        train_sig = inspect.signature(module.train_autoregressive)
        eval_sig = inspect.signature(module.evaluate_autoregressive)

        def checked_train(*args, **kwargs):
            train_sig.bind(*args, **kwargs)
            return spy.train_fn(*args, **kwargs)

        def checked_eval(*args, **kwargs):
            eval_sig.bind(*args, **kwargs)
            return spy.eval_fn(*args, **kwargs)

        adapter, _ = make_adapter(train_fn=checked_train, eval_fn=checked_eval)
        adapter.train((), "A", 1)
        adapter.evaluate((), "A")


class TestRealDependencies:
    def test_default_keys_come_from_jax_fold_in(self):
        jax = pytest.importorskip("jax")
        spy = Spy()
        base = jax.random.PRNGKey(0)
        adapter, _ = make_adapter(spy=spy, rng_key=base, fold_in=None)
        adapter.train((), "A", 2)
        adapter.evaluate((), "B")
        train_key = jax.random.fold_in(jax.random.fold_in(base, 0), 2)
        eval_key = jax.random.fold_in(jax.random.fold_in(base, 1), task_id("B"))
        assert bool((spy.train_calls[0]["key"] == train_key).all())
        assert bool((spy.eval_calls[0]["key"] == eval_key).all())

    def test_default_functions_are_the_fabricpc_training_functions(self):
        module = pytest.importorskip("fabricpc.training.train_autoregressive")
        adapter = AutoregressiveAdapter(
            STRUCTURE,
            OPTIMIZER,
            make_tasks(),
            {"num_epochs": 1},
            metric_key="perplexity",
            rng_key="base",
            fold_in=fake_fold_in,
        )
        assert adapter._train_fn is module.train_autoregressive
        assert adapter._eval_fn is module.evaluate_autoregressive


class TestDefaultFunctions:
    """A custom function is used as given, and only a missing one gets the default."""

    def fake_training_module(self, monkeypatch):
        module = types.ModuleType("fabricpc.training.train_autoregressive")
        module.train_autoregressive = lambda *args, **kwargs: "default train"
        module.evaluate_autoregressive = lambda *args, **kwargs: "default eval"
        monkeypatch.setitem(
            sys.modules, "fabricpc.training.train_autoregressive", module
        )
        return module

    def build(self, **fns):
        return AutoregressiveAdapter(
            STRUCTURE,
            OPTIMIZER,
            make_tasks(),
            {"num_epochs": 1},
            metric_key="perplexity",
            rng_key="base",
            fold_in=fake_fold_in,
            **fns,
        )

    def test_missing_functions_default_to_the_fabricpc_ones(self, monkeypatch):
        module = self.fake_training_module(monkeypatch)
        adapter = self.build()
        assert adapter._train_fn is module.train_autoregressive
        assert adapter._eval_fn is module.evaluate_autoregressive

    def test_a_falsy_custom_function_is_not_replaced_by_the_default(self, monkeypatch):
        module = self.fake_training_module(monkeypatch)
        custom_train = FalsyCallable(Spy().train_fn)
        adapter = self.build(train_fn=custom_train)
        assert adapter._train_fn is custom_train
        assert adapter._eval_fn is module.evaluate_autoregressive
        custom_eval = FalsyCallable(Spy().eval_fn)
        adapter = self.build(eval_fn=custom_eval)
        assert adapter._eval_fn is custom_eval
        assert adapter._train_fn is module.train_autoregressive


class TestRunAutoregressiveBenchmark:
    def protocol(self, **overrides):
        kwargs = dict(
            task_names=("A", "B", "C"),
            metric_name="perplexity",
            metric_direction=LOWER,
        )
        kwargs.update(overrides)
        return BenchmarkProtocol(**kwargs)

    def test_runs_end_to_end_and_computes_metrics(self):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        result = run_autoregressive_benchmark(
            self.protocol(), adapter, (), {"seed": 3, "lr": 0.001}
        )
        assert result.final_state == ("A-train", "B-train", "C-train")
        assert len(result.store) == 6
        assert result.metrics.average_forgetting.value == pytest.approx(3.0)
        assert result.metrics.backward_transfer.value == pytest.approx(-3.0)
        assert result.metadata["seed"] == 3
        assert result.metadata["adapter"]["metric_key"] == "perplexity"
        assert result.metadata["adapter"]["optimizer_state_policy"] == "reset_each_task"

    def test_parameters_flow_unchanged_from_one_task_to_the_next(self):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        initial = ("initial",)
        result = run_autoregressive_benchmark(self.protocol(), adapter, initial)
        returned = spy.train_returns
        # Task 1 trains from the initial parameters; every later task trains from
        # the very object the previous task returned (identity, not equality).
        assert spy.train_calls[0]["params"] is initial
        assert spy.train_calls[1]["params"] is returned[0]
        assert spy.train_calls[2]["params"] is returned[1]
        assert result.final_state is returned[2]
        # After stage i, the parameters scored are the ones stage i returned.
        evaluated = [call["params"] for call in spy.eval_calls]
        assert [sum(p is returned[i] for p in evaluated) for i in range(3)] == [1, 2, 3]

    def test_the_same_optimizer_is_used_for_every_task_and_no_state_is_passed(self):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        run_autoregressive_benchmark(self.protocol(), adapter, ())
        assert len(spy.train_calls) == 3
        assert all(call["optimizer"] is OPTIMIZER for call in spy.train_calls)
        # The only model state handed to training is the parameters themselves.
        assert all(isinstance(call["params"], tuple) for call in spy.train_calls)

    def test_keys_are_reproducible_and_a_task_is_scored_with_one_key(self):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        run_autoregressive_benchmark(self.protocol(), adapter, ())
        assert [c["key"] for c in spy.train_calls] == [
            "base/0/1",
            "base/0/2",
            "base/0/3",
        ]
        keys_for_a = {c["key"] for c in spy.eval_calls if c["loader"].name == "A"}
        assert keys_for_a == {f"base/1/{task_id('A')}"}

    def test_forward_transfer_through_the_adapter(self):
        table = {**PERPLEXITY, (0, "B"): 20.0, (0, "C"): 18.0, (1, "B"): 15.0}
        table[(2, "C")] = 12.0
        spy = Spy(table=table)
        adapter, _ = make_adapter(spy=spy)
        result = run_autoregressive_benchmark(
            self.protocol(measure_forward_transfer=True), adapter, ()
        )
        # Lower is better: ((20 - 15) + (18 - 12)) / 2 = 5.5 of helpful transfer.
        assert result.metrics.forward_transfer.value == pytest.approx(5.5)

    def test_missing_task_data_is_caught_before_training(self):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy, tasks=make_tasks(("A", "B")))
        with pytest.raises(ValueError, match="no data for tasks \\['C'\\]"):
            run_autoregressive_benchmark(self.protocol(), adapter, ())
        assert spy.train_calls == []

    def test_metric_must_match_the_adapters_metric_key(self):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        protocol = self.protocol(metric_name="accuracy", metric_direction=HIGHER)
        with pytest.raises(ValueError, match="does not match"):
            run_autoregressive_benchmark(protocol, adapter, ())
        assert spy.train_calls == []

    @pytest.mark.parametrize(
        "name, wrong_direction",
        [("perplexity", HIGHER), ("loss", HIGHER), ("accuracy", LOWER)],
    )
    def test_known_metric_with_the_wrong_direction_is_rejected(
        self, name, wrong_direction
    ):
        adapter, spy = make_adapter(metric_key=name)
        protocol = self.protocol(metric_name=name, metric_direction=wrong_direction)
        with pytest.raises(ValueError, match="but the protocol says"):
            run_autoregressive_benchmark(protocol, adapter, ())
        assert spy.train_calls == []

    def test_unknown_metric_names_accept_either_direction(self):
        adapter, spy = make_adapter(metric_key="f1")
        spy.metrics["f1"] = 0.7
        protocol = self.protocol(metric_name="f1", metric_direction=HIGHER)
        result = run_autoregressive_benchmark(protocol, adapter, ())
        assert result.metrics.final_average_performance.value == pytest.approx(0.7)

    @pytest.mark.parametrize(
        "bad_metadata", [[], "", 0, False, (), set(), "abc", [("seed", 1)]]
    )
    def test_invalid_metadata_is_rejected_before_training_even_when_empty(
        self, bad_metadata
    ):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        with pytest.raises(TypeError, match="metadata must be a mapping"):
            run_autoregressive_benchmark(self.protocol(), adapter, (), bad_metadata)
        assert spy.train_calls == []
        assert spy.eval_calls == []

    @pytest.mark.parametrize("no_metadata", [None, {}])
    def test_no_metadata_or_an_empty_mapping_is_fine(self, no_metadata):
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        result = run_autoregressive_benchmark(self.protocol(), adapter, (), no_metadata)
        assert set(result.metadata) == {"adapter"}

    def test_any_mapping_is_accepted_and_the_callers_metadata_is_not_modified(self):
        original = {"seed": 1}
        spy = Spy(table=PERPLEXITY)
        adapter, _ = make_adapter(spy=spy)
        result = run_autoregressive_benchmark(
            self.protocol(), adapter, (), types.MappingProxyType(original)
        )
        assert result.metadata["seed"] == 1
        assert original == {"seed": 1}

    def test_reserved_metadata_key_rejected(self):
        adapter, _ = make_adapter()
        with pytest.raises(ValueError, match="reserved key 'adapter'"):
            run_autoregressive_benchmark(self.protocol(), adapter, (), {"adapter": 1})

    def test_argument_types_are_checked(self):
        adapter, _ = make_adapter()
        with pytest.raises(TypeError, match="BenchmarkProtocol"):
            run_autoregressive_benchmark("protocol", adapter, ())
        with pytest.raises(TypeError, match="AutoregressiveAdapter"):
            run_autoregressive_benchmark(self.protocol(), object(), ())

    def test_a_missing_metric_key_stops_the_run_with_the_available_keys(self):
        spy = Spy()
        adapter, _ = make_adapter(spy=spy, metric_key="f1")
        protocol = self.protocol(metric_name="f1", metric_direction=HIGHER)
        with pytest.raises(BenchmarkRunError, match="no metric 'f1'") as info:
            run_autoregressive_benchmark(protocol, adapter, ())
        assert info.value.phase == "post_task"
        assert "accuracy" in str(info.value)
