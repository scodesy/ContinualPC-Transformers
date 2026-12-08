"""Bounded Jacobian-message joint corrections; no exact inverse or BP oracle.

Whole-vector JAX implements the products and global finiteness checks. The
message approximation can become an adjoint iteration on a feasible DAG; this
is not a strictly local production solver or a biological-plausibility claim.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax.flatten_util import ravel_pytree


def jacobi_inverse(operator, diagonal, rhs, *, passes: int):
    """m block-Jacobi inverse messages, starting at zero (first pass is diagonal)."""
    if passes < 1 or int(passes) != passes:
        raise ValueError("message passes must be a positive integer")

    def body(_, x):
        return x + (rhs - operator(x)) / diagonal

    return jax.lax.fori_loop(1, passes, body, rhs / diagonal)


def make_joint_update(
    problem: Any,
    *,
    method: str = "sync",
    passes: int = 2,
    rate: float = 1.0,
    eta: float = 0.002,
    alpha: float = 0.5,
):
    """Return joint q/u update and explicit provenance. All gradients are activities.

    sync: approximate block KKT Newton using Bm and Bm.T plus one actual HVP.
    frozen: same dual message correction with activities fixed, a causal control.
    extragrad: two-stage simultaneous saddle update with fixed eta/alpha.
    Fixed-rate updates permit transient KKT growth; nonfinite proposals are
    rejected visibly and cannot pass the run's acceptance gate.
    """
    if (
        method not in {"sync", "frozen", "extragrad"}
        or passes < 1
        or int(passes) != passes
        or not math.isfinite(rate)
        or rate <= 0
        or not math.isfinite(eta)
        or eta <= 0
        or not math.isfinite(alpha)
        or alpha < 0
    ):
        raise ValueError("invalid joint correction configuration")
    qtree = problem.unravel(problem.q0)
    diagonal, _ = ravel_pytree(
        {
            n: jnp.broadcast_to(problem.cscale[n] / problem.rscale[n], qtree[n].shape)
            for n in problem.names
        }
    )
    if not bool(jnp.all(jnp.isfinite(diagonal) & (diagonal > 0))):
        raise ValueError("invalid constraint diagonal")
    grad = jax.grad(problem.energy, 1)

    def update(params, q, u):
        r = problem.terms(params, q)[0]
        g = grad(params, q, u)
        if method == "extragrad":
            qp = q - eta * g
            up = u + alpha * r
            trial_q = q - eta * grad(params, qp, up)
            trial_u = u + alpha * problem.terms(params, qp)[0]
            messages, hvps = 0, 0
        else:
            _, A = jax.linearize(lambda x: problem.terms(params, x)[0], q)
            B = lambda rhs: jacobi_inverse(A, diagonal, rhs, passes=passes)
            BT = jax.linear_transpose(B, jnp.zeros_like(q))
            if method == "frozen":
                dq = jnp.zeros_like(q)
                h_dq = jnp.zeros_like(q)
                messages, hvps = passes - 1, 0
            else:
                dq = -B(r)
                h_dq = jax.jvp(lambda x: grad(params, x, u), (q,), (dq,))[1]
                messages, hvps = 2 * (passes - 1), 1
            du = -BT(g + h_dq)[0]
            trial_q = q + rate * dq
            trial_u = u + rate * du
        finite = jnp.all(jnp.isfinite(trial_q)) & jnp.all(jnp.isfinite(trial_u))
        return (
            jnp.where(finite, trial_q, q),
            jnp.where(finite, trial_u, u),
            {
                "jacobian_message_calls": jnp.asarray(messages, q.dtype),
                "curvature_products": jnp.asarray(hvps, q.dtype),
                "failed_primal_steps": (~finite).astype(jnp.int32),
            },
        )

    return update, {
        "method": method,
        "message_passes": passes,
        "joint_rate": rate if method != "extragrad" else None,
        "eta": eta if method == "extragrad" else None,
        "alpha": alpha if method == "extragrad" else None,
        "uses_bp_parameter_gradients": False,
        "uses_exact_inverse_or_adjoint": False,
        "global_runtime_reference": True,
        "message_count_scope": "inverse-approximation JVP/VJP products; activity-gradient and HVP work separately timed",
        "learning_timing": "coherent updated q/u",
        "globalization": "fixed rate; visible nonfinite guard",
    }
