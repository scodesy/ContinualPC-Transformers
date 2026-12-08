"""Bounded Jacobian-message corrections, without inverse/gradient oracles."""

from types import SimpleNamespace
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fabricpc.core.types import GraphParams, NodeParams
from diagnostics.pc_alm_synchronized import jacobi_inverse, make_joint_update
from diagnostics.pc_alm_convergence import initial_state, make_chunk


def problem():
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

    def forbidden(*args):
        raise AssertionError("oracle accessed")

    return SimpleNamespace(
        params=params,
        q0=jnp.array([0.7, jnp.sin(0.7)]),
        terms=terms,
        energy=energy,
        names=("h",),
        unravel=lambda x: {"h": x},
        cscale={"h": jnp.ones(2)},
        rscale={"h": jnp.ones(2)},
        inverse_flat=forbidden,
        bp=object(),
    )


def test_jacobi_known_triangular_system_and_transpose():
    with jax.enable_x64():
        A = jnp.array([[2.0, 0.0, 0.0], [-1.0, 3.0, 0.0], [0.2, -2.0, 4.0]])
        d = jnp.diag(A)
        b = jnp.array([1.0, 2.0, 3.0])
        v = jnp.array([0.5, -1.0, 2.0])
        op = lambda x: jacobi_inverse(lambda y: A @ y, d, x, passes=3)
        np.testing.assert_allclose(op(b), np.linalg.solve(A, b), atol=1e-12)
        BT = jax.linear_transpose(op, jnp.zeros(3))
        np.testing.assert_allclose(
            jnp.vdot(op(b), v), jnp.vdot(b, BT(v)[0]), atol=1e-12
        )
        assert not np.allclose(jacobi_inverse(lambda y: A @ y, d, b, passes=1), op(b))


def test_synchronized_correction_recovers_perturbed_nonlinear_root():
    with jax.enable_x64():
        p = problem()
        update, _ = make_joint_update(p, method="sync", passes=2, rate=1.0)
        state = initial_state(p)
        state["q"] = state["q"] + jnp.array([0.2, -0.15])
        run = make_chunk(
            p,
            eta=0.5,
            chunk_steps=16,
            joint_update=update,
            stop_kkt_tolerance=1e-9,
            min_active_steps=6,
        )
        final = run(state)
        assert final["converged"]
        assert final["work"]["active_updates"] >= 6
        np.testing.assert_allclose(final["q"], p.q0, atol=1e-9)
        np.testing.assert_allclose(final["u"], final["incoming"], atol=1e-12)
        np.testing.assert_allclose(
            jax.grad(p.energy, 1)(p.params, final["q"], final["incoming"]), 0, atol=1e-9
        )
        assert final["work"]["jacobian_message_calls"] > 0
        assert final["work"]["cg_iterations"] == 0
        again = run(final)
        np.testing.assert_array_equal(again["q"], final["q"])
        np.testing.assert_array_equal(again["u"], final["u"])
        assert again["work"]["active_updates"] == final["work"]["active_updates"]
        np.testing.assert_allclose(
            again["sum"].nodes["h"].weights["w"] - final["sum"].nodes["h"].weights["w"],
            16 * final["last"].nodes["h"].weights["w"],
            atol=1e-10,
        )
        # Local partial derivative with q/u stopped, rather than unrolled AD.
        expected = -(final["q"][0] - 0.7 + final["incoming"][0])
        np.testing.assert_allclose(
            final["last"].nodes["h"].weights["w"], expected, atol=1e-12
        )


def test_frozen_control_and_extragradient_known_update():
    with jax.enable_x64():
        p = problem()
        q = p.q0 + jnp.array([0.1, -0.1])
        u = jnp.zeros_like(q)
        frozen, _ = make_joint_update(p, method="frozen", passes=2, rate=1.0)
        qf, uf, _ = frozen(p.params, q, u)
        np.testing.assert_array_equal(qf, q)
        assert not np.allclose(uf, u)
        extra, _ = make_joint_update(p, method="extragrad", eta=0.002, alpha=0.5)
        grad = jax.grad(p.energy, 1)
        qp = q - 0.002 * grad(p.params, q, u)
        up = u + 0.5 * p.terms(p.params, q)[0]
        expected_q = q - 0.002 * grad(p.params, qp, up)
        expected_u = u + 0.5 * p.terms(p.params, qp)[0]
        qe, ue, _ = extra(p.params, q, u)
        np.testing.assert_allclose(qe, expected_q, atol=1e-12)
        np.testing.assert_allclose(ue, expected_u, atol=1e-12)


def test_bad_message_settings():
    for kwargs in [{"passes": 0}, {"rate": float("nan")}, {"method": "bad"}]:
        with pytest.raises(ValueError):
            make_joint_update(None, **kwargs)


def test_nonfinite_joint_proposal_is_visible_and_rejected():
    with jax.enable_x64():
        p = problem()
        p.energy = lambda params, q, u: jnp.sum(q) * jnp.nan
        update, _ = make_joint_update(p)
        q, u, counts = update(p.params, p.q0, jnp.zeros_like(p.q0))
        np.testing.assert_array_equal(q, p.q0)
        np.testing.assert_array_equal(u, jnp.zeros_like(p.q0))
        assert counts["failed_primal_steps"] == 1


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_synchronized_cli_keeps_weights_and_records_coherent_timing(tmp_path, dtype):
    import json
    from diagnostics.pc_alm_convergence import main

    output = tmp_path / dtype
    assert (
        main(
            [
                "--fixture",
                "tiny",
                "--method",
                "sync",
                "--budgets",
                ".02,.04",
                "--dtype",
                dtype,
                "--stop-kkt-tolerance",
                "1e-3" if dtype == "float32" else "1e-8",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    s = json.loads((output / "summary.json").read_text())
    assert s["parameter_hash_before"] == s["parameter_hash_after"]
    assert s["learning_timing"] == "coherent updated q/u"
    assert s["training_updates"] == 0 and not s["training_ready"]
    assert all(
        r["charged_cost_seconds"] >= r["target_cost_seconds"] for r in s["records"]
    )
