"""Regression checks for the frozen-weight PC-ALM diagnostic."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from diagnostics.pc_alm_probe import (
    Setting,
    compare_gradients,
    make_fixture,
    make_probe,
    main,
    parse_settings,
)
from fabricpc.experiments.forgetting_benchmark.sequential_trainer import params_hash


def test_bad_magnitude_fails_even_with_perfect_cosine():
    result = compare_gradients(
        {"w": jnp.array([0.01, 0.02])}, {"w": jnp.array([1.0, 2.0])}
    )
    assert result["cosine"] == pytest.approx(1.0)
    assert result["relative_error"] == pytest.approx(0.99)
    assert not result["passed"]


def test_zero_and_nonfinite_are_not_successes():
    for pc, bp, status in [
        (jnp.zeros(2), jnp.ones(2), "zero_pc"),
        (jnp.ones(2), jnp.zeros(2), "zero_bp"),
        (jnp.array([jnp.nan]), jnp.ones(1), "nonfinite"),
    ]:
        result = compare_gradients(pc, bp)
        assert result["status"] == status
        assert not result["passed"]
        json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "text", ["alm:0:1:2", "alm:.1:-1:2", "alm:nan:1:2", "bad:.1:1:2", "alm:.1:1:0"]
)
def test_invalid_settings(text):
    with pytest.raises(ValueError):
        parse_settings(text)


def test_same_batch_alpha_zero_matches_standard_pc_and_preserves_params():
    fixture = make_fixture("tiny", batch_size=1, num_batches=1)
    before = params_hash(fixture.params)
    batch, key = fixture.batches[0], fixture.keys[0]
    standard = make_probe(fixture.structure, Setting("pc", 0.01, 0.0, 3))
    alm = make_probe(fixture.structure, Setting("alm", 0.01, 0.0, 3))
    a, b = standard(fixture.params, batch, key), alm(fixture.params, batch, key)
    for name in a["modules"]:
        for metric in a["modules"][name]:
            np.testing.assert_allclose(
                a["modules"][name][metric],
                b["modules"][name][metric],
                rtol=1e-5,
                atol=1e-6,
            )
    assert params_hash(fixture.params) == before
    assert float(b["initial_dual_norm"]) == 0.0


@pytest.mark.parametrize("head_scale", [1.0, 0.2])
def test_declared_output_scale_normalization(head_scale):
    from dataclasses import replace

    fixture = make_fixture("tiny", batch_size=1, num_batches=1)
    structure = fixture.structure
    head_name = structure.task_map["y"]
    original = structure.nodes[head_name]
    head = original._with_graph_info(
        replace(
            original.node_info,
            node_config={
                **original.node_info.node_config,
                "output_energy_scale": head_scale,
            },
        )
    )
    fixture.structure = structure._replace(nodes={**structure.nodes, head_name: head})
    result = make_probe(fixture.structure, Setting("spike", 0.0, 0.0, 1))(
        fixture.params, fixture.batches[0], fixture.keys[0]
    )
    assert all(
        float(row["relative_error"]) < 0.01 for row in result["modules"].values()
    )


def test_cli_strict_json_and_refuses_overwrite(tmp_path):
    output = tmp_path / "run"
    args = ["--fixture", "tiny", "--settings", "alm:.01:0:2", "--output", str(output)]
    assert main(args) == 0
    report = json.loads((output / "summary.json").read_text())
    assert report["parameter_hash_before"] == report["parameter_hash_after"]
    assert report["training_updates"] == 0
    assert not report["training_ready"]
    assert report["records"][0]["modules"]
    with pytest.raises(FileExistsError):
        main(args)


def test_real_checkpoint_loader_without_training(tmp_path):
    from tests.test_domain_forgetting_data import build_tiny_caches, tiny_tokenizer
    from tests.test_domain_forgetting_runner import write_tiny_bert_checkpoint

    tokenizer = tiny_tokenizer(tmp_path)
    checkpoint = write_tiny_bert_checkpoint(tmp_path, tokenizer, depth=4)
    build_tiny_caches(tmp_path, tokenizer)
    fixture = make_fixture(
        "bert",
        checkpoint=str(checkpoint),
        data_dir=str(tmp_path / "data"),
        batch_size=4,
    )
    assert fixture.provenance["model_config"]["depth"] == 4
    assert len(fixture.batches) == 1


def test_alpha_zero_with_shared_dropout_masks():
    import jax
    from fabricpc.core.inference import InferencePCALM, InferenceSGD
    from fabricpc.training.train_mlm import get_graph_param_gradient_pcn_mlm

    fixture = make_fixture("tiny", dropout=0.1)
    gradients = []
    for inference in (
        InferenceSGD(eta_infer=0.01, infer_steps=3),
        InferencePCALM(eta_infer=0.01, infer_steps=3, alpha=0.0),
    ):
        structure = fixture.structure._replace(
            config={**fixture.structure.config, "inference": inference}
        )
        fn = jax.jit(
            lambda p, b, k: get_graph_param_gradient_pcn_mlm(p, b, structure, k)[0]
        )
        gradients.append(fn(fixture.params, fixture.batches[0], fixture.keys[0]))
    for a, b in zip(
        jax.tree_util.tree_leaves(gradients[0]),
        jax.tree_util.tree_leaves(gradients[1]),
        strict=True,
    ):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-7)
