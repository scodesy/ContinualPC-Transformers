"""Known-answer checks for cost-matched frozen-weight trajectories."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diagnostics.pc_alm_convergence import decompose, make_chunk, initial_state
from diagnostics.pc_alm_probe import make_fixture
from diagnostics.pc_alm_numerics import Problem, solve


def test_scale_and_direction_decomposition():
    radial = decompose(
        {
            "pc_norm": 2.0,
            "bp_norm": 1.0,
            "cosine": 1.0,
            "norm_ratio": 2.0,
            "relative_error": 1.0,
        }
    )
    assert radial["best_positive_scale"] == 0.5
    assert radial["error_after_oracle_scale"] == 0.0
    oblique = decompose(
        {
            "pc_norm": 2.0,
            "bp_norm": 1.0,
            "cosine": 0.8,
            "norm_ratio": 2.0,
            "relative_error": np.sqrt(1.8),
        }
    )
    np.testing.assert_allclose(oblique["error_after_oracle_scale"], 0.6)
    np.testing.assert_allclose(oblique["reconstructed_error"], np.sqrt(1.8))
    zero = decompose(
        {
            "pc_norm": 0.0,
            "bp_norm": 1.0,
            "cosine": 0.0,
            "norm_ratio": 0.0,
            "relative_error": 1.0,
        }
    )
    assert zero["error_after_oracle_scale"] == 1.0
    undefined = decompose({"pc_norm": None, "norm_ratio": None, "cosine": None})
    assert undefined["error_after_oracle_scale"] is None


def test_chunk_continuation_local_partials_and_averaging():
    with jax.enable_x64():
        f = make_fixture("tiny")
        f.params = jax.tree_util.tree_map(lambda p: p.astype(jnp.float64), f.params)
        p = Problem(f, 0, "rms_coordinates", 0.1)
        kernel = make_chunk(p, eta=0.002, chunk_steps=16)
        initial = initial_state(p)
        first = kernel(initial)
        second = kernel(first)
        all_four = make_chunk(p, eta=0.002, chunk_steps=32)(initial)
        for x, y in zip(
            jax.tree_util.tree_leaves(second),
            jax.tree_util.tree_leaves(all_four),
            strict=True,
        ):
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)
        reference = solve(p, eta=0.002, alpha=0.5, steps=32, average_fraction=0.5)
        tail = jax.tree_util.tree_map(
            lambda a, b: (a - b) / (16 * p.beta * p.count), second["sum"], first["sum"]
        )
        from diagnostics.pc_alm_numerics import _module_comparison

        actual = _module_comparison(tail, p.bp)
        for name, row in actual.items():
            for key in ("pc_norm", "relative_error"):
                np.testing.assert_allclose(
                    row[key], reference["modules"][name][key], rtol=1e-8, atol=1e-10
                )
            # Compare the projection in BP units. Cosine alone amplifies
            # roundoff when an early-layer gradient is nearly zero.
            expected = reference["modules"][name]
            np.testing.assert_allclose(
                row["cosine"] * row["norm_ratio"],
                expected["cosine"] * expected["norm_ratio"],
                rtol=1e-8,
                atol=1e-10,
            )
        # The next chunk uses the outgoing dual; snapshots use the incoming dual.
        np.testing.assert_allclose(
            second["u"],
            second["incoming"] + 0.5 * p.terms(p.params, second["q"])[0],
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.parametrize("method", ["rms", "global"])
def test_cli_keeps_weights_frozen_and_records_actual_cost(tmp_path, method):
    import json
    import pytest
    from diagnostics.pc_alm_convergence import main

    output = tmp_path / "trajectory"
    args = [
        "--fixture",
        "tiny",
        "--method",
        method,
        "--budgets",
        "2" if method == "global" else ".005,.01",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    s = json.loads((output / "summary.json").read_text())
    assert s["parameter_hash_before"] == s["parameter_hash_after"]
    assert s["training_updates"] == 0 and s["training_ready"] is False
    if method == "global":
        assert s["fixed_cycle_record"]["cycles"] == 4
        assert s["fixed_cycle_record"]["window_cycles"] == 2
    for r in s["records"]:
        assert r["charged_cost_seconds"] >= r["target_cost_seconds"]
        assert 0 < r["window_steps"] <= r["steps"]
    with pytest.raises(FileExistsError):
        main(args)


def test_primal_substeps_hold_dual_fixed_and_do_not_unroll_partials():
    from types import SimpleNamespace
    from fabricpc.core.types import GraphParams, NodeParams

    with jax.enable_x64():
        params = GraphParams(
            nodes={"h": NodeParams(weights={"w": jnp.array(2.0)}, biases={})}
        )

        def energy(p, q, u):
            residual = q - p.nodes["h"].weights["w"]
            return jnp.sum(0.5 * residual**2 + 0.5 * q**2 + u * residual)

        p = SimpleNamespace(
            params=params,
            q0=jnp.array([2.0]),
            energy=energy,
            terms=lambda p, q: (q - p.nodes["h"].weights["w"], 0.5 * jnp.sum(q * q)),
        )
        initial = initial_state(p)
        substeps = make_chunk(p, eta=0.1, chunk_steps=1, primal_steps=4, alpha=0.0)(
            initial
        )
        singles = make_chunk(p, eta=0.1, chunk_steps=4, alpha=0.0)(initial)
        np.testing.assert_allclose(substeps["q"], singles["q"], atol=1e-12)
        np.testing.assert_array_equal(substeps["u"], jnp.zeros(1))
        # Local derivative is -residual; differentiating through inference differs.
        np.testing.assert_allclose(
            substeps["last"].nodes["h"].weights["w"], 2.0 - substeps["q"][0], atol=1e-12
        )
        fast = make_chunk(p, eta=0.1, chunk_steps=1, alpha=0.5)(initial)
        slow = make_chunk(p, eta=0.1, chunk_steps=1, alpha=0.1)(initial)
        np.testing.assert_array_equal(fast["q"], slow["q"])
        np.testing.assert_allclose(fast["u"], 5 * slow["u"], atol=1e-12)
        assert not np.allclose(
            make_chunk(p, eta=0.1, chunk_steps=2, alpha=0.5)(initial)["q"],
            make_chunk(p, eta=0.1, chunk_steps=2, alpha=0.1)(initial)["q"],
        )


def test_invalid_accuracy_controls():
    import pytest

    for kwargs in [{"alpha": -1.0}, {"alpha": float("nan")}, {"primal_steps": 0}]:
        with pytest.raises(ValueError):
            make_chunk(None, eta=0.1, chunk_steps=1, **kwargs)
