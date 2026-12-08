"""Regression checks for stronger frozen-weight ALM conditioning."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from diagnostics.pc_alm_probe import make_fixture
from diagnostics.pc_alm_numerics import Problem, conditioning, solve
from diagnostics.pc_alm_conditioning import (
    equilibrate,
    conjugate_gradient,
    make_krylov_update,
    main,
)


def test_equilibration_preserves_feasible_forward_and_inverse():
    with jax.enable_x64():
        fixture = make_fixture("tiny")
        fixture.params = jax.tree_util.tree_map(
            lambda p: p.astype(jnp.float64), fixture.params
        )
        base = Problem(fixture, 0, "rms_coordinates", 0.1)
        original_r = {n: np.array(x) for n, x in base.rscale.items()}
        candidate, meta = equilibrate(base, rounds=2, probes=4, grouping="token")
        assert candidate is not base
        for n, x in base.rscale.items():
            np.testing.assert_array_equal(x, original_r[n])
        assert float(jnp.linalg.norm(candidate.residual_flat(candidate.q0))) < 1e-10
        measured = conditioning(candidate, iterations=3)
        assert measured["inverse_identity_relative_error"] < 1e-8
        assert meta["uses_bp_gradients"] is False


def test_calibration_does_not_depend_on_labels():
    with jax.enable_x64():
        fixture = make_fixture("tiny")
        fixture.params = jax.tree_util.tree_map(
            lambda p: p.astype(jnp.float64), fixture.params
        )
        first, _ = equilibrate(
            Problem(fixture, 0, "rms_coordinates", 0.1),
            rounds=1,
            probes=2,
            grouping="coordinate",
        )
        fixture.batches[0] = {
            **fixture.batches[0],
            "y": (fixture.batches[0]["y"] + 1) % 24,
        }
        second, _ = equilibrate(
            Problem(fixture, 0, "rms_coordinates", 0.1),
            rounds=1,
            probes=2,
            grouping="coordinate",
        )
        for n in first.names:
            np.testing.assert_array_equal(first.rscale[n], second.rscale[n])
            np.testing.assert_array_equal(first.cscale[n], second.cscale[n])


@pytest.mark.parametrize(
    "rounds,probes,grouping", [(0, 2, "token"), (1, 0, "token"), (1, 2, "bad")]
)
def test_bad_calibration_settings(rounds, probes, grouping):
    with pytest.raises(ValueError):
        equilibrate(None, rounds=rounds, probes=probes, grouping=grouping)


def test_known_diagonal_imbalance_is_removed():
    from types import SimpleNamespace

    class DiagonalProblem(Problem):
        def __init__(self):
            self.names = ("h",)
            self.diagonal = jnp.array([100.0, 0.01])
            self.rscale = {"h": jnp.ones((1, 2))}
            self.cscale = {"h": jnp.ones((1, 2))}
            self.state = SimpleNamespace(
                nodes={"h": SimpleNamespace(z_latent=jnp.zeros((1, 2)))}
            )
            self.q0 = jnp.zeros(2)
            self.unravel = lambda x: {"h": x.reshape(1, 2)}
            self.mode = "known_diagonal"

        def residual_flat(self, q):
            return (
                self.diagonal * self.cscale["h"].ravel() * q / self.rscale["h"].ravel()
            )

        def inverse_flat(self, r):
            return (
                r
                * self.rscale["h"].ravel()
                / (self.diagonal * self.cscale["h"].ravel())
            )

    with jax.enable_x64():
        candidate, _ = equilibrate(
            DiagonalProblem(), rounds=3, probes=2, grouping="coordinate"
        )
        result = conditioning(candidate, iterations=4)
        np.testing.assert_allclose(result["condition_estimate"], 1.0, rtol=1e-8)


def test_cg_known_system_zero_rhs_and_negative_curvature():
    with jax.enable_x64():
        matrix = jnp.array([[4.0, 1.0], [1.0, 3.0]])
        rhs = jnp.array([1.0, 2.0])
        x, stats = conjugate_gradient(
            lambda v: matrix @ v, rhs, max_iterations=8, tolerance=1e-10
        )
        np.testing.assert_allclose(
            x, np.linalg.solve(np.asarray(matrix), np.asarray(rhs)), rtol=1e-9
        )
        assert stats["iterations"] == 2
        assert stats["positive_curvature"]
        x, stats = conjugate_gradient(
            lambda v: v, jnp.zeros(2), max_iterations=4, tolerance=1e-6
        )
        np.testing.assert_array_equal(x, jnp.zeros(2))
        assert stats["iterations"] == 0
        _, stats = conjugate_gradient(
            lambda v: -v, rhs, max_iterations=4, tolerance=1e-6
        )
        assert not stats["positive_curvature"]


@pytest.mark.parametrize("live_curvature", [False, True])
def test_krylov_primal_update_decreases_fixed_dual_energy(live_curvature):
    with jax.enable_x64():
        fixture = make_fixture("tiny")
        fixture.params = jax.tree_util.tree_map(
            lambda p: p.astype(jnp.float64), fixture.params
        )
        problem = Problem(fixture, 0, "rms_coordinates", 0.1)
        update, _ = make_krylov_update(
            problem, damping=0.001, cg_steps=8, live_curvature=live_curvature
        )
        q = problem.q0
        dual = jnp.zeros_like(q)
        force = jax.grad(problem.energy, argnums=1)(problem.params, q, dual)
        new_q, stats = update(problem.params, q, dual, force)
        assert problem.energy(problem.params, new_q, dual) <= problem.energy(
            problem.params, q, dual
        )
        assert stats["failed_primal_steps"] == 0
        assert stats["cg_iterations"] > 0


def test_multi_batch_cli_preserves_weights_and_refuses_overwrite(tmp_path):
    import json

    output = tmp_path / "run"
    args = [
        "--fixture",
        "tiny",
        "--variant",
        "krylov",
        "--live-curvature",
        "--cg-steps",
        "4",
        "--batch-ids",
        "1,2",
        "--steps",
        "2",
        "--output",
        str(output),
    ]
    assert main(args) == 0
    result = json.loads((output / "summary.json").read_text())
    assert [r["batch"] for r in result["records"]] == [1, 2]
    assert result["parameter_hash_before"] == result["parameter_hash_after"]
    assert result["training_updates"] == 0 and result["training_ready"] is False
    assert all(r["calibration"]["global_reference"] for r in result["records"])
    assert all(r["calibration"]["live_curvature"] for r in result["records"])
    with pytest.raises(FileExistsError):
        main(args)


def test_krylov_path_keeps_local_parameter_partials():
    from types import SimpleNamespace
    from fabricpc.core.types import GraphParams, NodeParams

    with jax.enable_x64():
        params = GraphParams(
            nodes={"h": NodeParams(weights={"w": jnp.array(2.0)}, biases={})}
        )

        def energy(p, q, u):
            r = q - p.nodes["h"].weights["w"]
            return jnp.sum(0.5 * r * r + 0.5 * q * q + u * r)

        problem = SimpleNamespace(
            params=params,
            q0=jnp.array([2.0]),
            energy=energy,
            residual_flat=lambda q: q - 2.0,
            terms=lambda p, q: (q - p.nodes["h"].weights["w"], jnp.sum(0.5 * q * q)),
            bp=params,
            count=jnp.array(1.0),
            mode="raw",
            beta=1.0,
        )
        update, _ = make_krylov_update(problem, damping=0.01, cg_steps=4, eta=0.5)
        result = solve(
            problem,
            eta=0.5,
            alpha=0.5,
            steps=2,
            average_fraction=1.0,
            primal_update=update,
        )
        q1 = 2.0 - 0.5 * 2.0 / 1.01
        u1 = 0.5 * (q1 - 2.0)
        q2 = q1 - 0.5 * (2 * q1 - 2.0 + u1) / 1.01
        expected = ((2.0 - q1) + (2.0 - q2 - u1)) / 2
        np.testing.assert_allclose(
            result["modules"]["h"]["pc_norm"], expected, rtol=1e-8
        )
        assert result["failed_primal_steps"] == 0
