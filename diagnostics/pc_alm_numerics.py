"""Frozen-weight numerical reference for PC-ALM, not a training adapter.

The objective is beta*sum(masked CE) + .5||R^-1(z-f)||^2 + u.T R^-1(z-f).
Activities use coordinates q=C^-1 z. Raw: C=R=I; rms_residual: C=I,R=S;
rms_coordinates: C=R=S. S is initial per-token RMS, frozen in each solve.
Joint activity autodiff sums the same factor derivatives as local messages;
parameter derivatives hold activities, duals and scales fixed. The RMS modes
are diagnostic interventions motivated by the ViT report, not a reproduction
of its unavailable exact solver revision.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree

from diagnostics.pc_alm_probe import Fixture, _alignment, _assess, make_fixture
from diagnostics.pc_equilibrium_probe import write_json
from fabricpc.core.inference import gather_inputs
from fabricpc.core.scaling import scale_inputs
from fabricpc.experiments.forgetting_benchmark.sequential_trainer import params_hash
from fabricpc.training.train_mlm import (
    _loss_and_grad_backprop_mlm_no_update,
    _prepare_pcn_mlm_batch,
)


class Problem:
    """One immutable checkpoint/batch problem and its coordinate maps."""

    def __init__(self, fixture: Fixture, batch_id: int, mode: str, beta: float):
        if mode not in {"raw", "rms_residual", "rms_coordinates"}:
            raise ValueError("unknown conditioning mode")
        if not math.isfinite(beta) or beta <= 0:
            raise ValueError("beta must be positive and finite")
        self.params, self.structure = fixture.params, fixture.structure
        self.batch, self.key = fixture.batches[batch_id], fixture.keys[batch_id]
        self.mode, self.beta = mode, beta
        _, _, _, self.state, self.clamps = _prepare_pcn_mlm_batch(
            self.params, self.batch, self.structure, self.key
        )
        self.names = tuple(
            n
            for n in self.structure.node_order
            if n not in self.clamps and self.structure.nodes[n].node_info.in_degree > 0
        )
        self.head = self.structure.task_map["y"]
        self.rscale, self.cscale = {}, {}
        for name in self.names:
            z = self.state.nodes[name].z_latent
            rms = jnp.maximum(jnp.sqrt(jnp.mean(z * z, axis=-1, keepdims=True)), 1e-3)
            self.rscale[name] = rms if mode != "raw" else jnp.ones_like(rms)
            self.cscale[name] = rms if mode == "rms_coordinates" else jnp.ones_like(rms)
        qtree = {n: self.state.nodes[n].z_latent / self.cscale[n] for n in self.names}
        self.q0, self.unravel = ravel_pytree(qtree)
        self.count = jnp.sum(self.batch["loss_mask"])
        if float(self.count) <= 0:
            raise ValueError("empty masked batch")
        _, self.bp, _ = jax.jit(
            lambda p: _loss_and_grad_backprop_mlm_no_update(
                p, self.batch, self.structure, self.key
            )
        )(self.params)

    def terms(self, params: Any, q: jax.Array) -> tuple[jax.Array, jax.Array]:
        coordinates = self.unravel(q)
        state = self.state._replace(
            nodes={
                **self.state.nodes,
                **{
                    n: self.state.nodes[n]._replace(
                        z_latent=coordinates[n] * self.cscale[n]
                    )
                    for n in self.names
                },
            }
        )
        residuals = {}
        head_energy = jnp.array(0.0, dtype=q.dtype)
        for name in (*self.names, self.head):
            info = self.structure.nodes[name].node_info
            inputs = scale_inputs(
                gather_inputs(info, self.structure, state), info.scaling_config
            )
            _, projected = info.node_class.forward(
                params.nodes[name], inputs, state.nodes[name], info
            )
            if name == self.head:
                head_energy = jnp.sum(projected.energy) / info.node_config.get(
                    "output_energy_scale", 1.0
                )
            else:
                residuals[name] = (
                    state.nodes[name].z_latent - projected.z_mu
                ) / self.rscale[name]
        flat, _ = ravel_pytree(residuals)
        return flat, head_energy

    def energy(self, params: Any, q: jax.Array, dual: jax.Array) -> jax.Array:
        residual, output = self.terms(params, q)
        return (
            self.beta * output
            + 0.5 * jnp.vdot(residual, residual).real
            + jnp.vdot(dual, residual).real
        )

    def residual_flat(self, q: jax.Array) -> jax.Array:
        return self.terms(self.params, q)[0]

    def inverse_flat(self, innovation: jax.Array) -> jax.Array:
        """Nonlinear triangular map whose derivative at zero is A^-1."""
        noise = self.unravel(innovation)
        state = self.state
        for name in self.names:
            info = self.structure.nodes[name].node_info
            inputs = scale_inputs(
                gather_inputs(info, self.structure, state), info.scaling_config
            )
            _, predicted = info.node_class.forward(
                self.params.nodes[name], inputs, state.nodes[name], info
            )
            latent = predicted.z_mu + self.rscale[name] * noise[name]
            state = state._replace(
                nodes={**state.nodes, name: predicted._replace(z_latent=latent)}
            )
        flat, _ = ravel_pytree(
            {n: state.nodes[n].z_latent / self.cscale[n] for n in self.names}
        )
        return flat


def _module_comparison(grads: Any, bp: Any) -> dict[str, Any]:
    return {
        name: _assess(_alignment(node, bp.nodes[name]))
        for name, node in grads.nodes.items()
        if jax.tree_util.tree_leaves(node)
    }


def solve(
    problem: Problem,
    *,
    eta: float,
    alpha: float,
    steps: int,
    average_fraction: float = 0.0,
    primal_update: Callable | None = None,
) -> dict[str, Any]:
    """Sequential primal/dual solve with pre-dual endpoint/window derivatives."""
    if eta <= 0 or alpha < 0 or steps < 1 or not 0 <= average_fraction <= 1:
        raise ValueError("invalid solve configuration")
    window = max(1, math.ceil(steps * average_fraction)) if average_fraction else 0
    grad_q = jax.grad(problem.energy, argnums=1)
    grad_p = jax.grad(problem.energy, argnums=0)

    def run(params):
        q, dual = problem.q0, jnp.zeros_like(problem.q0)
        initial_force = jnp.linalg.norm(grad_q(params, q, dual))
        acc = jax.tree_util.tree_map(jnp.zeros_like, params) if window else ()
        work = {
            name: jnp.array(0, jnp.int32)
            for name in (
                "cg_iterations",
                "hessian_operator_calls",
                "backtracks",
                "failed_primal_steps",
            )
        }
        work["max_cg_relative_residual"] = jnp.array(0.0, q.dtype)

        def body(i, carry):
            q, dual, acc, max_q, max_dual, work = carry
            force = grad_q(params, q, dual)
            if primal_update is None:
                q = q - eta * force
            else:
                q, counts = primal_update(params, q, dual, force)
                work = {
                    name: (
                        jnp.maximum(value, counts[name])
                        if name == "max_cg_relative_residual"
                        else value + counts[name]
                    )
                    for name, value in work.items()
                }
            if window:
                acc = jax.lax.cond(
                    i >= steps - window,
                    lambda a: jax.tree_util.tree_map(
                        jnp.add,
                        a,
                        grad_p(
                            params,
                            jax.lax.stop_gradient(q),
                            jax.lax.stop_gradient(dual),
                        ),
                    ),
                    lambda a: a,
                    acc,
                )
            # Final primal step learns with its incoming dual, as in reference.
            dual = jax.lax.cond(
                i < steps - 1,
                lambda u: u + alpha * problem.terms(params, q)[0],
                lambda u: u,
                dual,
            )
            return (
                q,
                dual,
                acc,
                jnp.maximum(max_q, jnp.linalg.norm(q - problem.q0)),
                jnp.maximum(max_dual, jnp.linalg.norm(dual)),
                work,
            )

        q, dual, acc, max_q, max_dual, work = jax.lax.fori_loop(
            0,
            steps,
            body,
            (q, dual, acc, jnp.array(0.0, q.dtype), jnp.array(0.0, q.dtype), work),
        )
        endpoint = grad_p(params, jax.lax.stop_gradient(q), jax.lax.stop_gradient(dual))
        grads = (
            jax.tree_util.tree_map(lambda g: g / window, acc) if window else endpoint
        )
        grads = jax.tree_util.tree_map(
            lambda g: g / (problem.beta * problem.count), grads
        )
        endpoint = jax.tree_util.tree_map(
            lambda g: g / (problem.beta * problem.count), endpoint
        )
        residual, output = problem.terms(params, q)
        force = grad_q(params, q, dual)
        stats = {
            **work,
            "residual_norm": jnp.linalg.norm(residual),
            "dual_norm": jnp.linalg.norm(dual),
            "initial_force_norm": initial_force,
            "final_force_norm": jnp.linalg.norm(force),
            "displacement_norm": jnp.linalg.norm(q - problem.q0),
            "max_displacement_norm": max_q,
            "max_dual_norm": max_dual,
            "conditional_output_ce": output / problem.count,
            "gradient_dtype_bits": jnp.array(
                jax.tree_util.tree_leaves(grads)[0].dtype.itemsize * 8
            ),
        }
        modules = {
            n: _alignment(g, problem.bp.nodes[n])
            for n, g in grads.nodes.items()
            if jax.tree_util.tree_leaves(g)
        }
        endpoints = {
            n: _alignment(g, problem.bp.nodes[n])
            for n, g in endpoint.nodes.items()
            if jax.tree_util.tree_leaves(g)
        }
        return (
            modules,
            endpoints,
            stats,
            q.dtype,
            jax.tree_util.tree_leaves(grads)[0].dtype,
        )

    # dtypes are Python objects, so return only arrays across the JIT boundary.
    def arrays(params):
        modules, endpoints, stats, _, _ = run(params)
        return modules, endpoints, stats

    start = time.monotonic()
    modules, endpoints, stats = jax.block_until_ready(jax.jit(arrays)(problem.params))
    measured: dict[str, Any] = {k: float(v) for k, v in stats.items()}
    measured.update(
        modules={n: _assess(v) for n, v in modules.items()},
        endpoint_modules={n: _assess(v) for n, v in endpoints.items()},
        activity_dtype=str(problem.q0.dtype),
        gradient_dtype="float" + str(int(stats["gradient_dtype_bits"])),
        elapsed_seconds=time.monotonic() - start,
        averaged_steps=window,
        eta=eta,
        alpha=alpha,
        steps=steps,
        average_fraction=average_fraction,
        mode=problem.mode,
        beta=problem.beta,
    )
    measured["passed"] = (
        measured["failed_primal_steps"] == 0
        and all(r["passed"] for r in measured["modules"].values())
        and all(math.isfinite(float(v)) for v in stats.values())
    )
    return measured


def conditioning(problem: Problem, *, iterations: int = 12) -> dict[str, Any]:
    """Power estimates of ||A|| and ||A^-1|| at the initial feasible point.

    A is the square, triangular constraint Jacobian in the chosen coordinates.
    The product is an estimate of kappa_2, not a certified condition number.
    """
    start = time.monotonic()
    zero = jnp.zeros_like(problem.q0)
    _, A = jax.linearize(problem.residual_flat, problem.q0)
    _, invA = jax.linearize(problem.inverse_flat, zero)
    AT = jax.linear_transpose(A, zero)
    invAT = jax.linear_transpose(invA, zero)
    v = jax.random.normal(
        jax.random.PRNGKey(123), zero.shape, dtype=jnp.float32
    ).astype(zero.dtype)
    v = v / jnp.linalg.norm(v)

    def spectral(op, transpose):
        def body(_, x):
            y = transpose(op(x))[0]
            return y / jnp.maximum(jnp.linalg.norm(y), jnp.finfo(y.dtype).tiny)

        x = jax.lax.fori_loop(0, iterations, body, v)
        return jnp.linalg.norm(op(x))

    largest = jax.jit(lambda: spectral(A, AT))()
    inverse = jax.jit(lambda: spectral(invA, invAT))()
    identity_error = jax.jit(lambda: jnp.linalg.norm(A(invA(v)) - v))()
    jax.block_until_ready((largest, inverse, identity_error))
    return {
        "sigma_max_estimate": float(largest),
        "inverse_sigma_max_estimate": float(inverse),
        "condition_estimate": float(largest * inverse),
        "inverse_identity_relative_error": float(identity_error),
        "power_iterations": iterations,
        "dimension": int(zero.size),
        "mode": problem.mode,
        "residual_scale_min": min(float(jnp.min(s)) for s in problem.rscale.values()),
        "residual_scale_max": max(float(jnp.max(s)) for s in problem.rscale.values()),
        "elapsed_seconds": time.monotonic() - start,
        "limitation": "finite-power estimates at initial states; excludes output curvature, nonlinear trajectory and the full primal-dual iteration matrix",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=["tiny", "bert"], default="bert")
    parser.add_argument(
        "--precision", choices=["float32", "float64"], default="float64"
    )
    parser.add_argument(
        "--mode", choices=["raw", "rms_residual", "rms_coordinates"], default="raw"
    )
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--eta", type=float, default=0.01)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--steps", default="120,480")
    parser.add_argument("--average-fraction", type=float, default=0.0)
    parser.add_argument("--conditioning", action="store_true")
    parser.add_argument("--num-batches", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--budget-seconds", type=float, default=300.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    steps = [int(x) for x in args.steps.split(",")]
    if (
        any(x < 1 for x in steps)
        or not math.isfinite(args.budget_seconds)
        or args.budget_seconds <= 0
    ):
        parser.error("steps and budget must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    jax.config.update("jax_enable_x64", args.precision == "float64")
    fixture = make_fixture(args.fixture, num_batches=args.num_batches, seed=args.seed)
    original_hash = params_hash(fixture.params)
    dtype = jnp.float64 if args.precision == "float64" else jnp.float32
    fixture.params = jax.tree_util.tree_map(lambda p: p.astype(dtype), fixture.params)
    before = params_hash(fixture.params)
    root = Path(__file__).resolve().parents[1]
    sources = [
        Path(__file__),
        root / "diagnostics/pc_alm_probe.py",
        *sorted((root / "fabricpc").rglob("*.py")),
    ]
    manifest = {
        "arguments": {**vars(args), "output": str(args.output)},
        "jax_version": jax.__version__,
        "devices": [str(d) for d in jax.devices()],
        "source_sha256": {
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        "fixture": fixture.provenance,
        "checkpoint_original_parameter_hash": original_hash,
        "parameter_hash_before": before,
        "parameter_dtypes": sorted(
            {str(p.dtype) for p in jax.tree_util.tree_leaves(fixture.params)}
        ),
        "budget_policy": "checked between cases; does not preempt an in-flight compiled solve",
    }
    write_json(args.output / "manifest.json", manifest)
    records = []
    spectra = []
    stopped = False
    for batch in range(args.num_batches):
        problem = Problem(fixture, batch, args.mode, args.beta)
        if args.conditioning:
            print(
                f"conditioning {args.precision} {args.mode} batch={batch}", flush=True
            )
            result = conditioning(problem)
            result["batch"] = batch
            spectra.append(result)
            write_json(args.output / f"conditioning_{batch}.json", result)
        for count in steps:
            if time.monotonic() - start >= args.budget_seconds:
                stopped = True
                break
            print(
                f"solve {args.precision} {args.mode} beta={args.beta} eta={args.eta} alpha={args.alpha} T={count} avg={args.average_fraction} batch={batch}",
                flush=True,
            )
            result = solve(
                problem,
                eta=args.eta,
                alpha=args.alpha,
                steps=count,
                average_fraction=args.average_fraction,
            )
            result["batch"] = batch
            records.append(result)
            write_json(args.output / f"record_{batch}_{count}.json", result)
            print(
                f"  {result['elapsed_seconds']:.2f}s passed={result['passed']} residual={result['residual_norm']:.4g} force={result['final_force_norm']:.4g}",
                flush=True,
            )
            jax.clear_caches()
    after = params_hash(fixture.params)
    report = {
        "records": records,
        "conditioning": spectra,
        "budget_stopped": stopped,
        "elapsed_seconds": time.monotonic() - start,
        "parameter_hash_before": before,
        "parameter_hash_after": after,
        "training_updates": 0,
        "training_ready": False,
    }
    write_json(args.output / "summary.json", report)
    if before != after:
        raise RuntimeError("parameters changed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
