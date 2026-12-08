"""Global joint-KKT references and state repairs; never a training solver.

For triangular constraints r(q), B = d inverse(r) / dr = A^-1. The feasible
activities are inverse(0). Their dual is -B.T times the output activity force.
This is a reverse adjoint oracle, computationally related to BP. Its success
checks formulation/partials and must not promote iterative PC-ALM to training.
"""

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

from diagnostics.pc_alm_conditioning import make_krylov_update
from diagnostics.pc_alm_convergence import initial_state, make_chunk
from diagnostics.pc_alm_numerics import Problem, _module_comparison
from diagnostics.pc_alm_probe import make_fixture
from diagnostics.pc_equilibrium_probe import write_json
from fabricpc.experiments.forgetting_benchmark.sequential_trainer import params_hash
from fabricpc.training.train_backprop import compute_forward_pass
from fabricpc.core.inference import gather_inputs
from fabricpc.core.scaling import scale_inputs


def compute_matched_bp(problem: Problem):
    """Independent standard feedforward BP with the PC head's log-softmax loss.

    Existing BP uses log(probability+1e-10). Preserve that comparator unchanged;
    return this explicit matched-objective control and quantify its difference.
    """

    def loss(params):
        state = compute_forward_pass(
            params, problem.structure, problem.batch, problem.key, training=True
        )
        # Feedforward initialization retains z_mu/z_latent, not pre_activation.
        # Reproject the head on its differentiable feedforward inputs for logits.
        info = problem.structure.nodes[problem.head].node_info
        inputs = scale_inputs(
            gather_inputs(info, problem.structure, state), info.scaling_config
        )
        _, projected = info.node_class.forward(
            params.nodes[problem.head], inputs, state.nodes[problem.head], info
        )
        logits = projected.pre_activation
        targets = problem.batch["y"]
        if targets.ndim < logits.ndim:
            targets = jax.nn.one_hot(targets, logits.shape[-1], dtype=logits.dtype)
        mask = problem.batch["loss_mask"].astype(logits.dtype)
        count = jnp.maximum(jnp.sum(mask), 1.0)
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        probs = jnp.exp(log_probs)
        ce = -jnp.sum(targets * log_probs, axis=-1)
        legacy = -jnp.sum(targets * jnp.log(probs + 1e-10), axis=-1)
        target_prob = jnp.sum(targets * probs, axis=-1)
        factor = target_prob / (target_prob + 1e-10)
        return jnp.sum(ce * mask) / count, {
            "legacy_mean_loss": jnp.sum(legacy * mask) / count,
            "minimum_masked_target_probability": jnp.min(
                jnp.where(mask > 0, target_prob, jnp.inf)
            ),
            "legacy_token_gradient_factor_min": jnp.min(
                jnp.where(mask > 0, factor, jnp.inf)
            ),
            "legacy_token_gradient_factor_max": jnp.max(
                jnp.where(mask > 0, factor, 0.0)
            ),
        }

    (value, details), grads = jax.block_until_ready(
        jax.jit(jax.value_and_grad(loss, has_aux=True))(problem.params)
    )
    return grads, {
        "matched_mean_loss": float(value),
        **{n: float(v) for n, v in details.items()},
        "matched_vs_legacy_modules": _module_comparison(grads, problem.bp),
    }


def joint_target(problem: Problem):
    """Construct a global feasible/stationary reference, without reading BP grads."""
    zero = jnp.zeros_like(problem.q0)
    q, B = jax.linearize(problem.inverse_flat, zero)
    h = jax.grad(lambda x: problem.beta * problem.terms(problem.params, x)[1])(q)
    u = -jax.linear_transpose(B, zero)(h)[0]
    return q, u


def stationary_dual(problem: Problem, q):
    """Make the primal force zero at q; does not repair constraint feasibility."""
    r = problem.residual_flat(q)
    _, B = jax.linearize(problem.inverse_flat, r)
    force = jax.grad(problem.energy, 1)(problem.params, q, jnp.zeros_like(q))
    return -jax.linear_transpose(B, r)(force)[0]


def newton_direction(problem: Problem, q, u):
    """Exact global block solve of [[H,A.T],[A,0]] direction = -[g,r].

    B is linearized at the current residual, not at zero. No target q/u or BP
    parameter gradient enters this direction. The inverse/adjoint remain global.
    """
    r = problem.residual_flat(q)
    reconstructed, B = jax.linearize(problem.inverse_flat, r)
    BT = jax.linear_transpose(B, r)
    grad_q = jax.grad(problem.energy, 1)
    g = grad_q(problem.params, q, u)
    dq = -B(r)
    hdq = jax.jvp(lambda x: grad_q(problem.params, x, u), (q,), (dq,))[1]
    du = -BT(g + hdq)[0]
    # Independent application of the actual KKT Jacobian validates the block solve.
    _, AT = jax.vjp(problem.residual_flat, q)
    error_g = g + hdq + AT(du)[0]
    error_r = r + jax.jvp(problem.residual_flat, (q,), (dq,))[1]
    norm = jnp.sqrt(jnp.vdot(g, g).real + jnp.vdot(r, r).real)
    error = jnp.sqrt(jnp.vdot(error_g, error_g).real + jnp.vdot(error_r, error_r).real)
    return (
        dq,
        du,
        {
            "linear_relative_residual": error / jnp.maximum(norm, 1e-30),
            "inverse_reconstruction_error": jnp.linalg.norm(reconstructed - q),
        },
    )


def solve_joint(problem: Problem, q, u, *, max_steps: int = 8, tolerance: float = 1e-8):
    """Global block Newton with KKT-merit backtracking, from supplied state only."""
    if max_steps < 1 or tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("invalid joint reference budget/tolerance")
    start = time.monotonic()

    @jax.jit
    def measure(q, u):
        g = jax.grad(problem.energy, 1)(problem.params, q, u)
        r = problem.residual_flat(q)
        return jnp.linalg.norm(g), jnp.linalg.norm(r)

    direction = jax.jit(lambda q, u: newton_direction(problem, q, u))
    history = []
    attempts = []
    status = "iteration_limit"
    backtracks = 0

    def row(q, u, iteration, **extra):
        g, r = jax.block_until_ready(measure(q, u))
        return {
            "iteration": iteration,
            "force_norm": float(g),
            "residual_norm": float(r),
            "kkt_norm": math.hypot(float(g), float(r)),
            **extra,
        }

    current = row(q, u, 0)
    history.append(current)
    for iteration in range(1, max_steps + 1):
        if not math.isfinite(current["kkt_norm"]):
            status = "nonfinite"
            break
        if current["kkt_norm"] <= tolerance:
            status = "converged"
            break
        dq, du, stats = jax.block_until_ready(direction(q, u))
        accepted = False
        for k in range(9):
            rate = 2.0 ** (-k)
            candidate = row(
                q + rate * dq,
                u + rate * du,
                iteration,
                rate=rate,
                **{n: float(v) for n, v in stats.items()},
            )
            if (
                math.isfinite(candidate["kkt_norm"])
                and candidate["kkt_norm"] ** 2
                <= (1 - 1e-4 * rate) * current["kkt_norm"] ** 2
            ):
                q, u = q + rate * dq, u + rate * du
                current = candidate
                history.append(current)
                accepted = True
                backtracks += k
                break
        if not accepted:
            status = "line_search_failed"
        attempts.append(
            {
                "iteration": iteration,
                "accepted": accepted,
                "line_search_trials": k + 1,
                **{n: float(v) for n, v in stats.items()},
            }
        )
        if not accepted:
            backtracks += 9
            break
    if math.isfinite(current["kkt_norm"]) and current["kkt_norm"] <= tolerance:
        status = "converged"
    return (
        q,
        u,
        {
            "status": status,
            "converged": status == "converged",
            "history": history,
            "attempts": attempts,
            "backtracks": backtracks,
            "tolerance": tolerance,
            "elapsed_seconds": time.monotonic() - start,
            "global_reference": True,
            "uses_exact_inverse_and_adjoint": True,
            "training_ready": False,
        },
    )


def make_assessor(problem: Problem, matched_bp=None):
    """Stopped parameter partials and KKT diagnostics, with evaluation-only target."""

    @jax.jit
    def arrays(q, u, q_ref, u_ref):
        grads = jax.grad(problem.energy, 0)(
            problem.params, jax.lax.stop_gradient(q), jax.lax.stop_gradient(u)
        )
        grads = jax.tree_util.tree_map(
            lambda g: g / (problem.beta * problem.count), grads
        )
        g = jax.grad(problem.energy, 1)(problem.params, q, u)
        r = problem.residual_flat(q)
        gt, rt = problem.unravel(g), problem.unravel(r)
        ut, urt = problem.unravel(u), problem.unravel(u_ref)
        stats = {
            "force_norm": jnp.linalg.norm(g),
            "residual_norm": jnp.linalg.norm(r),
            "kkt_norm": jnp.sqrt(jnp.vdot(g, g).real + jnp.vdot(r, r).real),
            "q_distance": jnp.linalg.norm(q - q_ref),
            "dual_relative_error": jnp.linalg.norm(u - u_ref)
            / jnp.maximum(jnp.linalg.norm(u_ref), 1e-30),
            "gradient_dtype_bits": jnp.array(
                jax.tree_util.tree_leaves(grads)[0].dtype.itemsize * 8
            ),
        }
        blocks = {
            n: {
                "force_norm": jnp.linalg.norm(gt[n]),
                "physical_force_norm": jnp.linalg.norm(gt[n] / problem.cscale[n]),
                "residual_norm": jnp.linalg.norm(rt[n]),
                "physical_residual_norm": jnp.linalg.norm(rt[n] * problem.rscale[n]),
                "dual_relative_error": jnp.linalg.norm(ut[n] - urt[n])
                / jnp.maximum(jnp.linalg.norm(urt[n]), 1e-30),
            }
            for n in problem.names
        }
        from diagnostics.pc_alm_probe import _alignment

        modules = {
            n: _alignment(v, problem.bp.nodes[n])
            for n, v in grads.nodes.items()
            if jax.tree_util.tree_leaves(v)
        }
        matched = (
            modules
            if matched_bp is None
            else {
                n: _alignment(v, matched_bp.nodes[n])
                for n, v in grads.nodes.items()
                if jax.tree_util.tree_leaves(v)
            }
        )
        return modules, matched, stats, blocks

    def readout(q, u, q_ref, u_ref):
        from diagnostics.pc_alm_probe import _assess

        modules, matched, stats, blocks = jax.block_until_ready(
            arrays(q, u, q_ref, u_ref)
        )
        modules = {n: _assess(v) for n, v in modules.items()}
        matched = {n: _assess(v) for n, v in matched.items()}
        return {
            "modules": modules,
            "modules_matched_objective": matched,
            "stats": {n: float(v) for n, v in stats.items()},
            "blocks": {
                n: {k: float(x) for k, x in v.items()} for n, v in blocks.items()
            },
            "oracle_alignment_passed": all(v["passed"] for v in modules.values())
            and all(math.isfinite(float(v)) for v in stats.values()),
            "matched_objective_alignment_passed": all(
                v["passed"] for v in matched.values()
            )
            and all(math.isfinite(float(v)) for v in stats.values()),
            "activity_dtype": str(q.dtype),
            "dual_dtype": str(u.dtype),
            "gradient_dtype": "float" + str(int(stats["gradient_dtype_bits"])),
            "training_ready": False,
            "reference_only": True,
        }

    return readout


def assess_state(problem: Problem, q, u, q_ref, u_ref):
    return make_assessor(problem)(q, u, q_ref, u_ref)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=["tiny", "bert"], default="bert")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--dtype", choices=["float64", "float32"], default="float64")
    parser.add_argument("--reference-only", action="store_true")
    parser.add_argument("--trajectory-steps", type=int, default=64)
    parser.add_argument("--newton-steps", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if (
        args.batch < 0
        or args.trajectory_steps < 2
        or args.trajectory_steps % 2
        or args.newton_steps < 1
    ):
        parser.error("invalid batch or iteration budgets")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    jax.config.update("jax_enable_x64", True)
    f = make_fixture(args.fixture, num_batches=max(4, args.batch + 1), seed=0)
    dtype = jnp.float64 if args.dtype == "float64" else jnp.float32
    f.params = jax.tree_util.tree_map(lambda p: p.astype(dtype), f.params)
    before = params_hash(f.params)
    p = Problem(f, args.batch, "rms_coordinates", 0.1)
    if p.q0.dtype != dtype:
        raise RuntimeError("unexpected activity precision")
    root = Path(__file__).resolve().parents[1]
    sources = [
        *sorted((root / "fabricpc").rglob("*.py")),
        *sorted((root / "diagnostics").glob("pc_alm*.py")),
        root / "diagnostics/pc_equilibrium_probe.py",
    ]
    archive = args.output / "source_by_sha"
    archive.mkdir()
    hashes = {}
    for path in sources:
        content = path.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        hashes[str(path.relative_to(root))] = sha
        (archive / f"{sha}.py").write_bytes(content)
    write_json(
        args.output / "manifest.json",
        {
            "arguments": {**vars(args), "output": str(args.output)},
            "fixture": f.provenance,
            "source_sha256": hashes,
            "git_revision": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "parameter_hash_before": before,
            "dtype": args.dtype,
            "jax_version": jax.__version__,
            "devices": [str(x) for x in jax.devices()],
            "policy": "global inverse/adjoint diagnostic oracle only; never a PC-ALM training promotion",
        },
    )
    tick = time.monotonic()
    q_ref, u_ref = jax.block_until_ready(jax.jit(lambda: joint_target(p))())
    target_seconds = time.monotonic() - tick
    matched_bp, loss_comparison = compute_matched_bp(p)
    readout = make_assessor(p, matched_bp)
    cases = {"exact_joint_reference": readout(q_ref, u_ref, q_ref, u_ref)}
    write_json(args.output / "exact_reference.json", cases["exact_joint_reference"])
    print(
        f"reference built: KKT={cases['exact_joint_reference']['stats']['kkt_norm']:.6g}",
        flush=True,
    )
    newton = None
    trajectory = None
    if not args.reference_only:
        print("running unchanged finite PC-ALM trajectory", flush=True)
        tick = time.monotonic()
        update, _ = make_krylov_update(
            p, damping=0.01, cg_steps=64, eta=0.5, live_curvature=True
        )
        kernel = make_chunk(
            p, eta=0.5, chunk_steps=args.trajectory_steps // 2, update=update
        )
        first = jax.block_until_ready(kernel(initial_state(p)))
        last = jax.block_until_ready(kernel(first))
        trajectory_seconds = time.monotonic() - tick
        print(
            f"trajectory complete: {trajectory_seconds:.2f}s; computing repairs",
            flush=True,
        )
        q, u = last["q"], last["incoming"]
        cases["trajectory_endpoint"] = readout(q, u, q_ref, u_ref)
        averaged = jax.tree_util.tree_map(
            lambda a, b: (a - b) / ((args.trajectory_steps // 2) * p.beta * p.count),
            last["sum"],
            first["sum"],
        )
        trajectory = {
            "steps": args.trajectory_steps,
            "eta": 0.5,
            "alpha": 0.5,
            "cg_steps": 64,
            "seconds": trajectory_seconds,
            "modules_averaged": _module_comparison(averaged, p.bp),
            "work": {n: float(v) for n, v in last["work"].items()},
        }
        cases["restore_primal_only"] = readout(q_ref, u, q_ref, u_ref)
        cases["restore_target_dual_only"] = readout(q, u_ref, q_ref, u_ref)
        u_cond = jax.block_until_ready(jax.jit(lambda q: stationary_dual(p, q))(q))
        cases["stationary_dual_at_current_primal"] = readout(q, u_cond, q_ref, u_ref)
        write_json(args.output / "state_repairs.json", cases)
        print("solving global joint Newton reference from the trajectory", flush=True)
        qn, un, newton = solve_joint(
            p,
            q,
            u,
            max_steps=args.newton_steps,
            tolerance=1e-8 if args.dtype == "float64" else 1e-4,
        )
        cases["joint_newton_from_trajectory"] = readout(qn, un, q_ref, u_ref)
    after = params_hash(f.params)
    kkt_tolerance = 1e-8 if args.dtype == "float64" else 1e-4
    for case in cases.values():
        case["joint_reference_check_passed"] = (
            case["matched_objective_alignment_passed"]
            and case["stats"]["kkt_norm"] <= kkt_tolerance
        )
        if (
            case["activity_dtype"] != args.dtype
            or case["dual_dtype"] != args.dtype
            or case["gradient_dtype"] != args.dtype
        ):
            raise RuntimeError("unexpected reference precision")
    result = {
        "batch": args.batch,
        "dtype": args.dtype,
        "kkt_tolerance": kkt_tolerance,
        "cases": cases,
        "trajectory": trajectory,
        "loss_comparison": loss_comparison,
        "newton": newton,
        "target_seconds": target_seconds,
        "process_seconds": time.monotonic() - start,
        "parameter_hash_before": before,
        "parameter_hash_after": after,
        "training_updates": 0,
        "training_ready": False,
        "reference_only": True,
        "uses_global_exact_inverse_and_adjoint": True,
        "state_hashes": {
            n: hashlib.sha256(np.asarray(v).tobytes()).hexdigest()
            for n, v in [("q_ref", q_ref), ("u_ref", u_ref)]
        },
    }
    write_json(args.output / "summary.json", result)
    for name, case in cases.items():
        worst = max(
            v["relative_error"] if v["relative_error"] is not None else float("inf")
            for v in case["modules"].values()
        )
        matched_worst = max(
            v["relative_error"] if v["relative_error"] is not None else float("inf")
            for v in case["modules_matched_objective"].values()
        )
        print(
            f"{name}: legacy_error={worst:.6g} matched_error={matched_worst:.6g} KKT={case['stats']['kkt_norm']:.6g}",
            flush=True,
        )
    if after != before:
        raise RuntimeError("parameters changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
