"""Cost-accounted continuous ALM trajectories. Frozen weights; no training path."""

from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import subprocess
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.pc_alm_conditioning import equilibrate, make_krylov_update
from diagnostics.pc_alm_numerics import Problem, conditioning
from diagnostics.pc_alm_probe import make_fixture
from diagnostics.pc_alm_synchronized import make_joint_update
from diagnostics.pc_equilibrium_probe import write_json
from fabricpc.experiments.forgetting_benchmark.sequential_trainer import params_hash


def decompose(row: dict[str, Any]) -> dict[str, Any]:
    """Positive scalar oracle diagnoses direction error; never changes a gradient."""
    ratio_value, cosine_value = row["norm_ratio"], row["cosine"]
    ratio = float(ratio_value) if ratio_value is not None else float("nan")
    cosine = float(cosine_value) if cosine_value is not None else float("nan")
    if not math.isfinite(ratio) or not math.isfinite(cosine):
        return {
            **row,
            "best_positive_scale": None,
            "error_after_oracle_scale": None,
            "reconstructed_error": None,
        }
    cosine = max(-1.0, min(1.0, cosine))
    positive_cos = max(0.0, cosine) if row["pc_norm"] > 0 else 0.0
    return {
        **row,
        "best_positive_scale": positive_cos / ratio if ratio > 0 else 0.0,
        "error_after_oracle_scale": math.sqrt(max(0.0, 1 - positive_cos**2)),
        "reconstructed_error": math.sqrt(max(0.0, 1 + ratio**2 - 2 * ratio * cosine)),
    }


def initial_state(problem: Problem) -> dict[str, Any]:
    zero = jnp.zeros_like(problem.q0)
    zeros = jax.tree_util.tree_map(jnp.zeros_like, problem.params)
    return {
        "q": problem.q0,
        "u": zero,
        "incoming": zero,
        "last_start": problem.q0,
        "last_start_dual": zero,
        "converged": jnp.array(False),
        "sum": zeros,
        "last": zeros,
        "work": {
            name: jnp.array(0.0, problem.q0.dtype)
            for name in (
                "cg_iterations",
                "hessian_operator_calls",
                "backtracks",
                "failed_primal_steps",
                "max_cg_relative_residual",
                "jacobian_message_calls",
                "curvature_products",
                "kkt_evaluations",
                "active_updates",
            )
        },
    }


def make_chunk(
    problem: Problem,
    *,
    eta: float,
    chunk_steps: int,
    update=None,
    alpha: float = 0.5,
    primal_steps: int = 1,
    joint_update=None,
    stop_kkt_tolerance: float = 0.0,
    min_active_steps: int = 0,
):
    """Continue primal/dual state; accumulate pre-dual stopped parameter partials."""
    if (
        chunk_steps < 1
        or eta <= 0
        or not math.isfinite(eta)
        or alpha < 0
        or not math.isfinite(alpha)
        or primal_steps < 1
        or int(primal_steps) != primal_steps
        or not math.isfinite(stop_kkt_tolerance)
        or stop_kkt_tolerance < 0
        or min_active_steps < 0
        or int(min_active_steps) != min_active_steps
        or (joint_update is not None and (update is not None or primal_steps != 1))
    ):
        raise ValueError("invalid chunk settings")
    grad_q = jax.grad(problem.energy, argnums=1)
    grad_p = jax.grad(problem.energy, argnums=0)

    def accumulate_work(work, counts):
        return {
            n: (
                jnp.maximum(v, counts.get(n, 0))
                if n == "max_cg_relative_residual"
                else v + counts.get(n, 0)
            )
            for n, v in work.items()
        }

    def advance(_, state):
        q, u = state["q"], state["u"]
        work = state["work"]

        def primal(_, carry):
            q, work = carry
            force = grad_q(problem.params, q, u)
            if update is None:
                q = q - eta * force
            else:
                q, counts = update(problem.params, q, u, force)
                work = accumulate_work(work, counts)
            return q, work

        if joint_update is not None:
            q, learning_dual, counts = joint_update(problem.params, q, u)
            work = accumulate_work(work, counts)
            outgoing = learning_dual
        elif primal_steps == 1:
            q, work = primal(0, (q, work))
            learning_dual = u
            outgoing = u + alpha * problem.terms(problem.params, q)[0]
        else:
            q, work = jax.lax.fori_loop(0, primal_steps, primal, (q, work))
            learning_dual = u
            outgoing = u + alpha * problem.terms(problem.params, q)[0]
        g = grad_p(
            problem.params,
            jax.lax.stop_gradient(q),
            jax.lax.stop_gradient(learning_dual),
        )
        total = jax.tree_util.tree_map(jnp.add, state["sum"], g)
        converged = jnp.array(False)
        if stop_kkt_tolerance:
            force = grad_q(problem.params, q, learning_dual)
            residual = problem.terms(problem.params, q)[0]
            converged = (
                jnp.vdot(force, force).real + jnp.vdot(residual, residual).real
                <= stop_kkt_tolerance**2
            ) & (work["active_updates"] + 1 >= min_active_steps)
            outgoing = jnp.where(converged, learning_dual, outgoing)
            work = {**work, "kkt_evaluations": work["kkt_evaluations"] + 1}
        work = {**work, "active_updates": work["active_updates"] + 1}
        return {
            "q": q,
            "u": outgoing,
            "incoming": learning_dual,
            "last_start": state["q"],
            "last_start_dual": u,
            "converged": converged,
            "sum": total,
            "last": g,
            "work": work,
        }

    def hold(state):
        g = grad_p(
            problem.params,
            jax.lax.stop_gradient(state["q"]),
            jax.lax.stop_gradient(state["incoming"]),
        )
        return {
            **state,
            "u": state["incoming"],
            "last_start": state["q"],
            "last_start_dual": state["incoming"],
            "last": g,
            "sum": jax.tree_util.tree_map(jnp.add, state["sum"], g),
        }

    def step(i, state):
        return jax.lax.cond(state["converged"], hold, lambda s: advance(i, s), state)

    body = step if stop_kkt_tolerance else advance
    return jax.jit(lambda state: jax.lax.fori_loop(0, chunk_steps, body, state))


def make_readout(problem: Problem):
    def readout(state, prefix, window):
        denominator = problem.beta * problem.count
        tail = jax.tree_util.tree_map(
            lambda a, b: (a - b) / (window * denominator), state["sum"], prefix
        )
        endpoint = jax.tree_util.tree_map(lambda g: g / denominator, state["last"])
        residual = problem.terms(problem.params, state["q"])[0]
        force = jax.grad(problem.energy, argnums=1)(
            problem.params, state["q"], state["incoming"]
        )
        before = jax.grad(problem.energy, argnums=1)(
            problem.params, state["last_start"], state["last_start_dual"]
        )
        after_dual = jax.grad(problem.energy, argnums=1)(
            problem.params, state["q"], state["u"]
        )
        physical_r = problem.unravel(residual)
        physical_f = problem.unravel(force)
        stats = {
            **state["work"],
            "gradient_dtype_bits": jnp.array(
                jax.tree_util.tree_leaves(tail)[0].dtype.itemsize * 8
            ),
            "residual_norm": jnp.linalg.norm(residual),
            "force_norm": jnp.linalg.norm(force),
            "primal_force_before_norm": jnp.linalg.norm(before),
            "primal_force_reduction_ratio": jnp.linalg.norm(force)
            / jnp.maximum(jnp.linalg.norm(before), 1e-30),
            "force_after_dual_norm": jnp.linalg.norm(after_dual),
            "dual_increment_norm": jnp.linalg.norm(state["u"] - state["incoming"]),
            "physical_residual_norm": jnp.sqrt(
                sum(
                    jnp.sum((physical_r[n] * problem.rscale[n]) ** 2)
                    for n in problem.names
                )
            ),
            "physical_force_norm": jnp.sqrt(
                sum(
                    jnp.sum((physical_f[n] / problem.cscale[n]) ** 2)
                    for n in problem.names
                )
            ),
            "dual_norm": jnp.linalg.norm(state["incoming"]),
            "displacement_norm": jnp.linalg.norm(state["q"] - problem.q0),
        }
        from diagnostics.pc_alm_probe import _alignment

        def compare(g):
            return {
                n: _alignment(v, problem.bp.nodes[n])
                for n, v in g.nodes.items()
                if jax.tree_util.tree_leaves(v)
            }

        return compare(tail), compare(endpoint), stats

    return jax.jit(readout)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=["tiny", "bert"], default="bert")
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--primal-steps", type=int, default=1)
    parser.add_argument("--cg-steps", type=int, default=64)
    parser.add_argument("--message-passes", type=int, default=2)
    parser.add_argument("--joint-rate", type=float, default=1.0)
    parser.add_argument("--stop-kkt-tolerance", type=float, default=0.0)
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument(
        "--start", choices=["feedforward", "perturbed"], default="feedforward"
    )
    parser.add_argument(
        "--method",
        choices=["rms", "coordinate", "global", "sync", "frozen", "extragrad"],
        required=True,
    )
    parser.add_argument("--budgets", default="12,24,48")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    budgets = [float(x) for x in args.budgets.split(",")]
    if (
        args.batch < 0
        or not math.isfinite(args.alpha)
        or args.alpha < 0
        or args.primal_steps < 1
        or args.cg_steps < 1
        or args.message_passes < 1
        or not math.isfinite(args.joint_rate)
        or args.joint_rate <= 0
        or not math.isfinite(args.stop_kkt_tolerance)
        or args.stop_kkt_tolerance < 0
        or (args.method in {"sync", "frozen", "extragrad"} and args.primal_steps != 1)
        or not budgets
        or any(not math.isfinite(b) or b <= 0 for b in budgets)
        or budgets != sorted(set(budgets))
    ):
        parser.error(
            "need unique increasing positive finite budgets and nonnegative batch"
        )
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    jax.config.update("jax_enable_x64", True)
    f = make_fixture(args.fixture, num_batches=max(4, args.batch + 1), seed=0)
    dtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    f.params = jax.tree_util.tree_map(lambda p: p.astype(dtype), f.params)
    before = params_hash(f.params)
    p = Problem(f, args.batch, "rms_coordinates", 0.1)
    root = Path(__file__).resolve().parents[1]
    paths = [
        Path(__file__),
        root / "diagnostics/pc_alm_numerics.py",
        root / "diagnostics/pc_alm_conditioning.py",
        root / "diagnostics/pc_alm_probe.py",
        root / "diagnostics/pc_alm_synchronized.py",
        root / "diagnostics/pc_equilibrium_probe.py",
        *sorted((root / "fabricpc").rglob("*.py")),
    ]
    snapshots = args.output / "source_by_sha"
    snapshots.mkdir()
    hashes = {}
    for path in paths:
        content = path.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        hashes[str(path.relative_to(root))] = sha
        (snapshots / f"{sha}.py").write_bytes(content)
    manifest = {
        "arguments": {**vars(args), "output": str(args.output)},
        "fixture": f.provenance,
        "parameter_hash_before": before,
        "git_revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "git_branch": subprocess.check_output(
            ["git", "branch", "--show-current"], text=True
        ).strip(),
        "source_sha256": hashes,
        "jax_version": jax.__version__,
        "devices": [str(x) for x in jax.devices()],
        "dtype": args.dtype,
        "timing_policy": "calibration including compilation + synchronized warmed solver execution; excludes kernel warmup, fixture/BP setup and readout; chunk overshoot recorded",
    }
    write_json(args.output / "manifest.json", manifest)
    setup_seconds = time.monotonic() - started
    cal_start = time.monotonic()
    calibration: dict[str, Any] = {}
    eta, update, chunk_steps = 0.002, None, 8
    joint_update = None
    if args.method == "coordinate":
        p, calibration = equilibrate(p, rounds=3, probes=8, grouping="coordinate")
        geometry = conditioning(p, iterations=8)
        eta = min(0.02, 0.8 / geometry["sigma_max_estimate"] ** 2)
        calibration["geometry"] = geometry
    elif args.method == "global":
        eta, chunk_steps = 0.5, 1
        update, calibration = make_krylov_update(
            p, damping=0.01, cg_steps=args.cg_steps, eta=eta, live_curvature=True
        )
    elif args.method in {"sync", "frozen", "extragrad"}:
        eta = 0.002 if args.method == "extragrad" else args.joint_rate
        chunk_steps = 1
        joint_update, calibration = make_joint_update(
            p,
            method=args.method,
            passes=args.message_passes,
            rate=args.joint_rate,
            eta=0.002,
            alpha=args.alpha,
        )
    cal_seconds = time.monotonic() - cal_start
    state = initial_state(p)
    min_active_steps = (
        (2 if args.method == "sync" else 1)
        * math.ceil(len(p.names) / args.message_passes)
        if args.method in {"sync", "frozen"}
        else 0
    )
    manifest["minimum_active_steps"] = min_active_steps
    if args.start == "perturbed":
        q = state["q"] + 0.01 * jax.random.normal(
            jax.random.PRNGKey(901 + args.batch),
            state["q"].shape,
            dtype=state["q"].dtype,
        )
        state = {**state, "q": q, "last_start": q}
    manifest["initial_q_sha256"] = hashlib.sha256(
        np.asarray(state["q"]).tobytes()
    ).hexdigest()
    manifest["start_policy"] = (
        "q0 + .01*N(0,I), seed 901+batch"
        if args.start == "perturbed"
        else "feasible feedforward"
    )
    manifest["learning_timing"] = (
        "coherent updated q/u"
        if joint_update is not None
        else "pre-dual endpoint partial"
    )
    write_json(args.output / "manifest.json", manifest)
    kernel = make_chunk(
        p,
        eta=eta,
        chunk_steps=chunk_steps,
        update=update,
        alpha=args.alpha,
        primal_steps=args.primal_steps,
        joint_update=joint_update,
        stop_kkt_tolerance=args.stop_kkt_tolerance,
        min_active_steps=min_active_steps,
    )
    warm = time.monotonic()
    jax.block_until_ready(kernel(state))  # Discard warmup state; inference restarts.
    warm_seconds = time.monotonic() - warm
    readout = make_readout(p)
    cost, steps, records = cal_seconds, 0, []
    prefixes: dict[float, tuple[Any, int, float]] = {}
    read_seconds = 0.0
    cycle_prefix, cycle_state, cycle_cost = None, None, None
    first_kkt = None
    from diagnostics.pc_alm_probe import _assess

    for budget in budgets:
        while cost < budget or steps == 0:
            for target in budgets:
                if cost >= target / 2 and target not in prefixes:
                    prefixes[target] = (state["sum"], steps, cost)
            tick = time.monotonic()
            state = jax.block_until_ready(kernel(state))
            cost += time.monotonic() - tick
            steps += chunk_steps
            if first_kkt is None and bool(state["converged"]):
                first_kkt = {
                    "charged_seconds": cost,
                    "step": steps,
                    "active_updates": float(state["work"]["active_updates"]),
                }
            if args.method in {"global", "sync", "frozen", "extragrad"} and steps == 2:
                cycle_prefix = state["sum"]
            if args.method in {"global", "sync", "frozen", "extragrad"} and steps == 4:
                cycle_state, cycle_cost = state, cost
        prefix, prefix_steps, prefix_cost = prefixes.get(
            budget, (initial_state(p)["sum"], 0, cal_seconds)
        )
        # At least one step; an initial compilation-calibration overrun is explicit.
        if steps == prefix_steps:
            prefix, prefix_steps, prefix_cost = initial_state(p)["sum"], 0, cal_seconds
        tick = time.monotonic()
        avg, endpoint, stats = jax.block_until_ready(
            readout(state, prefix, jnp.asarray(steps - prefix_steps))
        )
        read_seconds += time.monotonic() - tick
        modules = {n: decompose(_assess(row)) for n, row in avg.items()}
        endpoints = {n: decompose(_assess(row)) for n, row in endpoint.items()}
        finite = all(math.isfinite(float(v)) for v in stats.values())
        record = {
            "batch": args.batch,
            "method": args.method,
            "target_cost_seconds": budget,
            "charged_cost_seconds": cost,
            "overshoot_seconds": max(0.0, cost - budget),
            "solver_seconds": cost - cal_seconds,
            "steps": steps,
            "primal_updates": steps * args.primal_steps,
            "alpha": args.alpha if args.method not in {"sync", "frozen"} else None,
            "primal_steps_per_dual": args.primal_steps,
            "cg_steps": args.cg_steps if args.method == "global" else 0,
            "message_passes": (
                args.message_passes if args.method in {"sync", "frozen"} else 0
            ),
            "joint_rate": (
                args.joint_rate if args.method in {"sync", "frozen"} else None
            ),
            "kkt_converged": bool(state["converged"]),
            "first_kkt_convergence": first_kkt,
            "minimum_active_steps": min_active_steps,
            "activity_dtype": str(state["q"].dtype),
            "dual_dtype": str(state["incoming"].dtype),
            "gradient_dtype": "float" + str(int(stats["gradient_dtype_bits"])),
            "window_steps": steps - prefix_steps,
            "window_start_step": prefix_steps,
            "window_start_cost_seconds": prefix_cost,
            "modules": modules,
            "endpoint_modules": endpoints,
            "stats": {n: float(v) for n, v in stats.items()},
            "finite": finite
            and all(r["status"] != "nonfinite" for r in modules.values()),
            "passed": finite
            and float(stats["failed_primal_steps"]) == 0
            and all(r["passed"] for r in modules.values()),
            "endpoint_passed": finite
            and float(stats["failed_primal_steps"]) == 0
            and all(r["passed"] for r in endpoints.values()),
        }
        records.append(record)
        if any(
            record[k] != args.dtype
            for k in ["activity_dtype", "dual_dtype", "gradient_dtype"]
        ):
            raise RuntimeError("unexpected solve precision")
        write_json(args.output / f"record_{budget:g}.json", record)
        worst = max(
            r["relative_error"] if r["relative_error"] is not None else float("inf")
            for r in modules.values()
        )
        print(
            f"{args.method} batch={args.batch} budget={budget:g}s actual={cost:.3f}s steps={steps} worst={worst:.6g}",
            flush=True,
        )
        if not record["finite"]:
            break
    after = params_hash(f.params)
    fixed_cycle_record = None
    if cycle_state is not None and cycle_prefix is not None:
        tick = time.monotonic()
        avg, endpoint, stats = jax.block_until_ready(
            readout(cycle_state, cycle_prefix, jnp.asarray(2))
        )
        read_seconds += time.monotonic() - tick
        fixed_cycle_record = {
            "cycles": 4,
            "window_cycles": 2,
            "charged_cost_seconds": cycle_cost,
            "primal_updates": 4 * args.primal_steps,
            "modules": {n: decompose(_assess(v)) for n, v in avg.items()},
            "endpoint_modules": {n: decompose(_assess(v)) for n, v in endpoint.items()},
            "stats": {n: float(v) for n, v in stats.items()},
        }
        write_json(args.output / "cycle_4.json", fixed_cycle_record)
    summary = {
        "records": records,
        "fixed_cycle_record": fixed_cycle_record,
        "parameter_hash_before": before,
        "parameter_hash_after": after,
        "training_updates": 0,
        "training_ready": False,
        "eta": eta,
        "alpha": args.alpha if args.method not in {"sync", "frozen"} else None,
        "learning_timing": manifest["learning_timing"],
        "first_kkt_convergence": first_kkt,
        "primal_steps_per_dual": args.primal_steps,
        "beta": 0.1,
        "chunk_steps": chunk_steps,
        "calibration": calibration,
        "calibration_seconds": cal_seconds,
        "setup_seconds": setup_seconds,
        "kernel_compile_warmup_seconds": warm_seconds,
        "readout_seconds": read_seconds,
        "process_seconds": time.monotonic() - started,
    }
    write_json(args.output / "summary.json", summary)
    if after != before:
        raise RuntimeError("parameters changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
