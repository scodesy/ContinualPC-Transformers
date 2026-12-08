"""Known-answer tests for the numerical PC-ALM investigation."""

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.pc_alm_probe import make_fixture, make_probe, Setting
from diagnostics.pc_alm_numerics import Problem, solve, conditioning


def test_unscaled_reference_matches_production_alm():
    fixture = make_fixture("tiny")
    problem = Problem(fixture, 0, "raw", 1.0)
    reference = solve(problem, eta=0.01, alpha=0.3, steps=4, average_fraction=0.0)
    actual = make_probe(fixture.structure, Setting("alm", 0.01, 0.3, 4))(
        fixture.params, fixture.batches[0], fixture.keys[0]
    )
    for name in reference["modules"]:
        np.testing.assert_allclose(
            reference["modules"][name]["pc_norm"],
            actual["modules"][name]["pc_norm"],
            rtol=1e-4,
            atol=1e-6,
        )
        np.testing.assert_allclose(
            reference["modules"][name]["relative_error"],
            actual["modules"][name]["relative_error"],
            rtol=1e-4,
            atol=1e-6,
        )


def test_constraint_inverse_and_scaling_preserve_forward_point():
    with jax.enable_x64():
        fixture = make_fixture("tiny")
        fixture.params = jax.tree_util.tree_map(
            lambda p: p.astype(jnp.float64), fixture.params
        )
        for mode in ("raw", "rms_residual", "rms_coordinates"):
            problem = Problem(fixture, 0, mode, 0.1)
            assert float(jnp.linalg.norm(problem.residual_flat(problem.q0))) < 1e-10
            result = conditioning(problem, iterations=3)
            assert result["inverse_identity_relative_error"] < 1e-8
            assert result["sigma_max_estimate"] > 0
            assert result["condition_estimate"] >= 1.0 - 1e-8


def test_averaged_gradient_is_partial_derivative_not_unrolled_gradient():
    fixture = make_fixture("tiny")
    problem = Problem(fixture, 0, "rms_coordinates", 0.1)
    one = solve(problem, eta=0.01, alpha=0.3, steps=1, average_fraction=0.5)
    endpoint = solve(problem, eta=0.01, alpha=0.3, steps=1, average_fraction=0.0)
    for name in one["modules"]:
        np.testing.assert_allclose(
            one["modules"][name]["pc_norm"],
            endpoint["modules"][name]["pc_norm"],
            atol=1e-6,
        )
    assert one["averaged_steps"] == 1


def test_actual_double_precision_activities_and_gradients():
    with jax.enable_x64():
        fixture = make_fixture("tiny")
        fixture.params = jax.tree_util.tree_map(
            lambda p: p.astype(jnp.float64), fixture.params
        )
        problem = Problem(fixture, 0, "raw", 1.0)
        assert problem.q0.dtype == jnp.float64
        result = solve(problem, eta=0.01, alpha=0.3, steps=2, average_fraction=0.0)
        assert result["activity_dtype"] == "float64"
        assert result["gradient_dtype"] == "float64"


def test_power_estimator_on_known_diagonal_system():
    from types import SimpleNamespace

    with jax.enable_x64():
        diagonal = jnp.array([2.0, 0.5])
        problem = SimpleNamespace(
            q0=jnp.zeros(2),
            residual_flat=lambda q: diagonal * q,
            inverse_flat=lambda r: r / diagonal,
            rscale={"h": jnp.ones(1)},
            mode="known_diagonal",
        )
        result = conditioning(problem, iterations=12)
        np.testing.assert_allclose(result["sigma_max_estimate"], 2.0, rtol=1e-8)
        np.testing.assert_allclose(result["condition_estimate"], 4.0, rtol=1e-8)


def test_two_step_window_matches_known_local_partials():
    from types import SimpleNamespace
    from fabricpc.core.types import GraphParams, NodeParams

    with jax.enable_x64():
        params = GraphParams(
            nodes={"h": NodeParams(weights={"w": jnp.array(2.0)}, biases={})}
        )

        def energy(p, q, u):
            residual = q - p.nodes["h"].weights["w"]
            return jnp.sum(0.5 * residual**2 + 0.5 * q**2 + u * residual)

        problem = SimpleNamespace(
            params=params,
            q0=jnp.array([2.0]),
            energy=energy,
            terms=lambda p, q: (q - p.nodes["h"].weights["w"], jnp.sum(0.5 * q**2)),
            bp=params,
            count=jnp.array(1.0),
            mode="raw",
            beta=1.0,
        )
        result = solve(problem, eta=0.1, alpha=0.5, steps=2, average_fraction=1.0)
        # q1=1.8,u1=-.1,q2=1.65; local dE/dw=.2 and .45.
        np.testing.assert_allclose(result["modules"]["h"]["pc_norm"], 0.325, rtol=1e-8)
        np.testing.assert_allclose(
            result["endpoint_modules"]["h"]["pc_norm"], 0.45, rtol=1e-8
        )
