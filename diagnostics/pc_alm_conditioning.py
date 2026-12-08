"""Frozen-weight ALM preconditioner experiments; never applies weight updates."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from diagnostics.pc_alm_numerics import Problem, conditioning, solve
from diagnostics.pc_alm_probe import make_fixture
from diagnostics.pc_equilibrium_probe import write_json
from fabricpc.experiments.forgetting_benchmark.sequential_trainer import params_hash


def conjugate_gradient(
    operator, rhs: jax.Array, *, max_iterations: int = 32, tolerance: float = 1e-3
):
    """Truncated linear CG with explicit curvature and true-residual checks."""
    if max_iterations < 1 or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("invalid CG configuration")
    norm2 = jnp.vdot(rhs, rhs).real
    initial = (
        jnp.zeros_like(rhs),
        rhs,
        rhs,
        norm2,
        jnp.array(0, jnp.int32),
        jnp.all(jnp.isfinite(rhs)),
    )

    def condition(carry):
        _, _, _, rr, k, good = carry
        return (k < max_iterations) & (rr > tolerance**2 * norm2) & good

    def body(carry):
        x, r, p, rr, k, good = carry
        Ap = operator(p)
        curvature = jnp.vdot(p, Ap).real
        good = good & jnp.isfinite(curvature) & (curvature > 0)
        rate = jnp.where(
            good, rr / jnp.maximum(curvature, jnp.finfo(rhs.dtype).tiny), 0.0
        )
        x = x + rate * p
        r = r - rate * Ap
        new_rr = jnp.vdot(r, r).real
        p = r + (new_rr / jnp.maximum(rr, jnp.finfo(rhs.dtype).tiny)) * p
        return x, r, p, new_rr, k + 1, good & jnp.isfinite(new_rr)

    x, _, _, _, iterations, good = jax.lax.while_loop(condition, body, initial)
    relative = jnp.linalg.norm(operator(x) - rhs) / jnp.maximum(
        jnp.sqrt(norm2), jnp.finfo(rhs.dtype).tiny
    )
    return x, {
        "iterations": iterations,
        "positive_curvature": good,
        "relative_residual": relative,
        "operator_calls": iterations + 1,
    }


def make_krylov_update(
    problem: Problem,
    *,
    damping: float = 0.001,
    cg_steps: int = 32,
    eta: float = 1.0,
    live_curvature: bool = False,
):
    """Global reference: initial or live (A.T A + damping I)^-1 primal metric.

    No BP gradient enters this construction. Coupled Krylov reductions are
    global, so this is not evidence of a factor-local production algorithm.
    Backtracking tests the actual fixed-dual nonlinear augmented objective.
    """
    if (
        not math.isfinite(damping)
        or damping <= 0
        or cg_steps < 1
        or not math.isfinite(eta)
        or eta <= 0
    ):
        raise ValueError("invalid Krylov preconditioner")
    start = time.monotonic()
    zero = jnp.zeros_like(problem.q0)
    _, A = jax.linearize(problem.residual_flat, problem.q0)
    AT = jax.linear_transpose(A, zero)

    def hessian(v):
        return AT(A(v))[0] + damping * v

    def update(params, q, dual, force):
        operator = hessian
        if live_curvature:
            _, current_A = jax.linearize(lambda x: problem.terms(params, x)[0], q)
            current_AT = jax.linear_transpose(current_A, zero)
            operator = lambda v: current_AT(current_A(v))[0] + damping * v
        direction, cg = conjugate_gradient(
            operator, force, max_iterations=cg_steps, tolerance=1e-3
        )
        value = problem.energy(params, q, dual)
        slope = jnp.vdot(force, direction).real
        trial = problem.energy(params, q - eta * direction, dual)

        def unacceptable(rate, energy):
            return (~jnp.isfinite(energy)) | (energy > value - 1e-4 * rate * slope)

        def cond(carry):
            k, rate, energy = carry
            return (k < 8) & unacceptable(rate, energy)

        def backtrack(carry):
            k, rate, _ = carry
            rate = rate * 0.5
            return k + 1, rate, problem.energy(params, q - rate * direction, dual)

        count, rate, energy = jax.lax.while_loop(
            cond,
            backtrack,
            (jnp.array(0, jnp.int32), jnp.asarray(eta, dtype=q.dtype), trial),
        )
        accepted = (
            (~unacceptable(rate, energy))
            & cg["positive_curvature"]
            & jnp.isfinite(slope)
            & (slope >= 0)
        )
        new_q = jnp.where(accepted, q - rate * direction, q)
        return new_q, {
            "cg_iterations": cg["iterations"],
            "hessian_operator_calls": cg["operator_calls"],
            "backtracks": count,
            "failed_primal_steps": (~accepted).astype(jnp.int32),
            "max_cg_relative_residual": cg["relative_residual"],
        }

    return update, {
        "damping": damping,
        "cg_steps": cg_steps,
        "eta": eta,
        "calibration_seconds": time.monotonic() - start,
        "global_reference": True,
        "live_curvature": live_curvature,
        "uses_bp_gradients": False,
        "uses_exact_adjoint_inverse": False,
    }


def equilibrate(
    problem: Problem,
    *,
    rounds: int = 3,
    probes: int = 8,
    grouping: str = "token",
    seed: int = 321,
) -> tuple[Problem, dict[str, Any]]:
    """Bounded stochastic row/column norm equilibration, with no label signal.

    If row/column squared norms of A are r2/c2, multiply rows by r2^-1/4
    and columns by c2^-1/4. Since A=d[R^-1(z-f)]/d[C^-1 z], this means
    R*=r2^1/4 and C*=c2^-1/4. Each update is clipped to [1/4,4], and
    cumulative changes relative to the supplied coordinates to [1/32,32].
    Rademacher probes have identity covariance; token grouping averages the
    diagonal estimates across channels. Scales are frozen for subsequent solves.
    """
    if rounds < 1 or probes < 1 or grouping not in {"token", "coordinate"}:
        raise ValueError("invalid equilibration settings")
    start = time.monotonic()
    candidate = copy.copy(problem)
    candidate.rscale, candidate.cscale = dict(problem.rscale), dict(problem.cscale)
    history = []
    for iteration in range(rounds):
        zero = jnp.zeros_like(candidate.q0)
        _, A = jax.linearize(candidate.residual_flat, candidate.q0)
        AT = jax.linear_transpose(A, zero)
        key = jax.random.fold_in(jax.random.PRNGKey(seed), iteration)
        rows_key, columns_key = jax.random.split(key)

        def estimates():
            v = jax.random.rademacher(rows_key, (probes, zero.size), dtype=zero.dtype)
            w = jax.random.rademacher(
                columns_key, (probes, zero.size), dtype=zero.dtype
            )
            row2 = jnp.mean(jax.vmap(A)(v) ** 2, axis=0)
            column2 = jnp.mean(jax.vmap(lambda y: AT(y)[0])(w) ** 2, axis=0)
            return row2, column2

        row2, column2 = jax.block_until_ready(jax.jit(estimates)())
        row_tree, column_tree = candidate.unravel(row2), candidate.unravel(column2)
        for name in candidate.names:
            r, c = row_tree[name], column_tree[name]
            if grouping == "token":
                r, c = jnp.mean(r, axis=-1, keepdims=True), jnp.mean(
                    c, axis=-1, keepdims=True
                )
            r_update = jnp.clip(jnp.maximum(r, 1e-12) ** 0.25, 0.25, 4.0)
            c_update = jnp.clip(jnp.maximum(c, 1e-12) ** -0.25, 0.25, 4.0)
            candidate.rscale[name] = problem.rscale[name] * jnp.clip(
                candidate.rscale[name] * r_update / problem.rscale[name], 1 / 32, 32
            )
            candidate.cscale[name] = problem.cscale[name] * jnp.clip(
                candidate.cscale[name] * c_update / problem.cscale[name], 1 / 32, 32
            )
        candidate.q0, _ = ravel_pytree(
            {
                n: candidate.state.nodes[n].z_latent / candidate.cscale[n]
                for n in candidate.names
            }
        )
        jax.block_until_ready(candidate.q0)
        history.append(
            {
                "round": iteration + 1,
                "mean_row_squared_norm": float(jnp.mean(row2)),
                "mean_column_squared_norm": float(jnp.mean(column2)),
            }
        )
    candidate.mode = f"equilibrated_{grouping}"
    metadata: dict[str, Any] = {
        "rounds": rounds,
        "probes": probes,
        "grouping": grouping,
        "seed": seed,
        "elapsed_seconds": time.monotonic() - start,
        "uses_bp_gradients": False,
        "uses_labels": False,
        "history": history,
        "scales": {},
    }
    for name in candidate.names:
        metadata["scales"][name] = {
            field: {
                "min": float(jnp.min(scale)),
                "max": float(jnp.max(scale)),
                "sha256": hashlib.sha256(np.asarray(scale).tobytes()).hexdigest(),
            }
            for field, scale in [
                ("residual", candidate.rscale[name]),
                ("activity", candidate.cscale[name]),
            ]
        }
    return candidate, metadata


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=["bert", "tiny"], default="bert")
    parser.add_argument(
        "--variant", choices=["rms", "token", "coordinate", "krylov"], default="token"
    )
    parser.add_argument("--batch-ids", default="0")
    parser.add_argument("--steps", type=int, default=480)
    parser.add_argument("--eta", default="auto")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--probes", type=int, default=8)
    parser.add_argument("--cg-steps", type=int, default=32)
    parser.add_argument("--damping", type=float, default=0.001)
    parser.add_argument("--live-curvature", action="store_true")
    parser.add_argument("--spectrum-iterations", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-seconds", type=float, default=300.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    batch_ids = [int(x) for x in args.batch_ids.split(",")]
    if (
        not batch_ids
        or min(batch_ids) < 0
        or len(set(batch_ids)) != len(batch_ids)
        or args.steps < 1
        or args.spectrum_iterations < 1
        or args.rounds < 1
        or args.probes < 1
        or args.cg_steps < 1
        or not math.isfinite(args.damping)
        or args.damping <= 0
        or not math.isfinite(args.budget_seconds)
        or args.budget_seconds <= 0
    ):
        parser.error("invalid positive budgets, indices or calibration settings")
    fixed_eta = None if args.eta == "auto" else float(args.eta)
    if fixed_eta is not None and (not math.isfinite(fixed_eta) or fixed_eta <= 0):
        parser.error("eta must be positive/finite or auto")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    jax.config.update("jax_enable_x64", True)
    fixture = make_fixture(
        args.fixture, num_batches=max(4, max(batch_ids) + 1), seed=args.seed
    )
    fixture.params = jax.tree_util.tree_map(
        lambda p: p.astype(jnp.float64), fixture.params
    )
    before = params_hash(fixture.params)
    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__),
        root / "diagnostics/pc_alm_numerics.py",
        root / "diagnostics/pc_alm_probe.py",
        *sorted((root / "fabricpc").rglob("*.py")),
    ]
    manifest = {
        "arguments": {**vars(args), "output": str(args.output)},
        "fixture": fixture.provenance,
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "git_status": subprocess.check_output(
            ["git", "status", "--short"], cwd=root, text=True
        ),
        "source_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "parameter_hash_before": before,
        "dtype": "float64",
        "beta": 0.1,
        "alpha": 0.5,
        "average_fraction": 0.5,
        "eta_rule": "diagonal: min(.02,.8/sigma_max_estimate**2); krylov: 1 with backtracking; unless explicitly fixed",
        "budget_policy": "checked between batches; does not preempt in-flight JAX calls",
    }
    write_json(args.output / "manifest.json", manifest)
    (args.output / "source_reference.py.txt").write_bytes(Path(__file__).read_bytes())
    records = []
    stopped = False
    for batch_id in batch_ids:
        if time.monotonic() - start >= args.budget_seconds:
            stopped = True
            break
        case_start = time.monotonic()
        problem = Problem(fixture, batch_id, "rms_coordinates", 0.1)
        print(f"batch={batch_id} variant={args.variant}: calibrating", flush=True)
        calibration = {
            "elapsed_seconds": 0.0,
            "uses_bp_gradients": False,
            "uses_labels": False,
        }
        if args.variant in {"token", "coordinate"}:
            problem, calibration = equilibrate(
                problem, rounds=args.rounds, probes=args.probes, grouping=args.variant
            )
        geometry = conditioning(problem, iterations=args.spectrum_iterations)
        eta = (
            fixed_eta
            if fixed_eta is not None
            else (
                1.0
                if args.variant == "krylov"
                else min(0.02, 0.8 / geometry["sigma_max_estimate"] ** 2)
            )
        )
        update = None
        if args.variant == "krylov":
            update, krylov_meta = make_krylov_update(
                problem,
                damping=args.damping,
                cg_steps=args.cg_steps,
                eta=eta,
                live_curvature=args.live_curvature,
            )
            calibration.update(
                krylov_meta, elapsed_seconds=krylov_meta["calibration_seconds"]
            )
        write_json(
            args.output / f"calibration_{batch_id}.json",
            {"calibration": calibration, "geometry": geometry, "eta": eta},
        )
        if time.monotonic() - start >= args.budget_seconds:
            stopped = True
            break
        print(
            f"  kappa~{geometry['condition_estimate']:.1f} eta={eta:.6g}, solving T={args.steps}",
            flush=True,
        )
        result = solve(
            problem,
            eta=eta,
            alpha=0.5,
            steps=args.steps,
            average_fraction=0.5,
            primal_update=update,
        )
        result.update(
            batch=batch_id,
            calibration=calibration,
            geometry=geometry,
            variant=args.variant,
        )
        result["total_case_seconds"] = time.monotonic() - case_start
        records.append(result)
        write_json(args.output / f"record_{batch_id}.json", result)
        worst = max(
            v["relative_error"] if v["relative_error"] is not None else float("inf")
            for v in result["modules"].values()
        )
        print(
            f"  solve={result['elapsed_seconds']:.2f}s total={result['total_case_seconds']:.2f}s worst_error={worst:.5g} passed={result['passed']}",
            flush=True,
        )
        jax.clear_caches()
    after = params_hash(fixture.params)
    write_json(
        args.output / "summary.json",
        {
            "records": records,
            "budget_stopped": stopped,
            "parameter_hash_before": before,
            "parameter_hash_after": after,
            "training_updates": 0,
            "training_ready": False,
            "elapsed_seconds": time.monotonic() - start,
        },
    )
    if before != after:
        raise RuntimeError("parameters changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
