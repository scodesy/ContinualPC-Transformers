"""Known-answer joint-KKT checks; reference adjoints never authorize training."""

from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fabricpc.core.types import GraphParams, NodeParams
from diagnostics.pc_alm_joint_reference import (
    joint_target,
    stationary_dual,
    newton_direction,
    solve_joint,
    assess_state,
)


def nonlinear_problem():
    params = GraphParams(
        nodes={"h": NodeParams(weights={"w": jnp.array(0.7)}, biases={})}
    )

    def terms(p, q):
        return (
            jnp.array([q[0] - p.nodes["h"].weights["w"], q[1] - jnp.sin(q[0])]),
            0.5 * (q[1] - 1.2) ** 2,
        )

    def energy(p, q, u):
        r, l = terms(p, q)
        return 0.1 * l + 0.5 * jnp.vdot(r, r) + jnp.vdot(u, r)

    def inverse(r):
        x = params.nodes["h"].weights["w"] + r[0]
        return jnp.array([x, jnp.sin(x) + r[1]])

    q0 = inverse(jnp.zeros(2))
    bp = GraphParams(
        nodes={
            "h": NodeParams(
                weights={"w": (jnp.sin(0.7) - 1.2) * jnp.cos(0.7)}, biases={}
            )
        }
    )
    return SimpleNamespace(
        params=params,
        q0=q0,
        beta=0.1,
        count=jnp.array(1.0),
        terms=terms,
        energy=energy,
        inverse_flat=inverse,
        residual_flat=lambda q: terms(params, q)[0],
        bp=bp,
        names=("h",),
        unravel=lambda x: {"h": x},
        rscale={"h": jnp.ones(2)},
        cscale={"h": jnp.ones(2)},
    )


def test_joint_reference_is_kkt_root_and_local_partial_matches_known_gradient():
    with jax.enable_x64():
        p = nonlinear_problem()
        q, u = joint_target(p)
        np.testing.assert_allclose(p.residual_flat(q), 0, atol=1e-12)
        np.testing.assert_allclose(jax.grad(p.energy, 1)(p.params, q, u), 0, atol=1e-12)
        r = assess_state(p, q, u, q, u)
        assert r["oracle_alignment_passed"]
        assert r["modules"]["h"]["relative_error"] < 1e-10
        assert r["training_ready"] is False
        # The reference uses the head activity derivative, not BP parameters.
        p.bp = object()
        again = joint_target(p)
        np.testing.assert_allclose(again[1], u, atol=1e-12)


def test_inverse_at_current_residual_and_block_newton_equations():
    with jax.enable_x64():
        p = nonlinear_problem()
        q = p.q0 + jnp.array([0.3, -0.2])
        u = jnp.array([0.4, -0.3])
        np.testing.assert_allclose(p.inverse_flat(p.residual_flat(q)), q, atol=1e-12)
        dq, du, stats = newton_direction(p, q, u)

        def F(q, u):
            return jnp.concatenate(
                [jax.grad(p.energy, 1)(p.params, q, u), p.residual_flat(q)]
            )

        np.testing.assert_allclose(
            jax.jvp(F, (q, u), (dq, du))[1], -F(q, u), atol=1e-10
        )
        assert stats["linear_relative_residual"] < 1e-10
        conditional = stationary_dual(p, q)
        np.testing.assert_allclose(
            jax.grad(p.energy, 1)(p.params, q, conditional), 0, atol=1e-10
        )
        assert jnp.linalg.norm(p.residual_flat(q)) > 0.1


def test_joint_newton_converges_from_infeasible_state_without_target_input():
    with jax.enable_x64():
        p = nonlinear_problem()
        q = p.q0 + jnp.array([0.3, -0.2])
        u = jnp.array([0.4, -0.3])
        qn, un, result = solve_joint(p, q, u, max_steps=8, tolerance=1e-10)
        assert result["converged"]
        target_q, target_u = joint_target(p)
        np.testing.assert_allclose(qn, target_q, atol=1e-9)
        np.testing.assert_allclose(un, target_u, atol=1e-9)
        merits = [r["kkt_norm"] for r in result["history"]]
        assert all(b <= a for a, b in zip(merits, merits[1:]))


def test_actual_tiny_graph_reference_and_beta_normalization():
    from diagnostics.pc_alm_probe import make_fixture
    from diagnostics.pc_alm_numerics import Problem

    with jax.enable_x64():
        f = make_fixture("tiny")
        f.params = jax.tree_util.tree_map(lambda p: p.astype(jnp.float64), f.params)
        first = Problem(f, 0, "rms_coordinates", 0.1)
        second = Problem(f, 0, "rms_coordinates", 0.2)
        q, u = joint_target(first)
        q2, u2 = joint_target(second)
        np.testing.assert_allclose(q2, q, atol=1e-12)
        np.testing.assert_allclose(u2, 2 * u, atol=1e-10)
        actual = assess_state(first, q, u, q, u)
        assert actual["oracle_alignment_passed"]
        from diagnostics.pc_alm_joint_reference import compute_matched_bp, make_assessor

        matched, details = compute_matched_bp(first)
        exact = make_assessor(first, matched)(q, u, q, u)
        assert (
            max(
                r["relative_error"] for r in exact["modules_matched_objective"].values()
            )
            < 1e-10
        )
        assert details["matched_mean_loss"] >= details["legacy_mean_loss"]
        assert 0 < details["legacy_token_gradient_factor_min"] < 1


@pytest.mark.parametrize("reference_only", [True, False])
def test_reference_cli_frozen_weights_and_no_training_promotion(
    tmp_path, reference_only
):
    import json
    import pytest
    from diagnostics.pc_alm_joint_reference import main

    output = tmp_path / "reference"
    args = ["--fixture", "tiny", "--trajectory-steps", "4", "--output", str(output)]
    if reference_only:
        args.append("--reference-only")
    assert main(args) == 0
    s = json.loads((output / "summary.json").read_text())
    assert s["cases"]["exact_joint_reference"]["oracle_alignment_passed"]
    assert s["parameter_hash_before"] == s["parameter_hash_after"]
    assert s["training_updates"] == 0 and not s["training_ready"]
    if not reference_only:
        assert s["newton"]["converged"]
        assert s["cases"]["joint_newton_from_trajectory"][
            "joint_reference_check_passed"
        ]
    with pytest.raises(FileExistsError):
        main(args)
