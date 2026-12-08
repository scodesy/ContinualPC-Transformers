"""Frozen-weight PC-ALM gradient diagnostic; never applies optimizer updates.

Run ``python -m diagnostics.pc_alm_probe --help``. A setting is
``method:eta:alpha:steps``, separated by commas. Sequential ALM is the primary
method; ``sim`` is an explicitly separate simultaneous-timing ablation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from diagnostics.pc_equilibrium_probe import write_json
from fabricpc.core.inference import (
    InferenceBase,
    InferencePCALM,
    InferenceSGD,
    InferenceSpikingPrecision,
)
from fabricpc.experiments.domain_forgetting.data import load_domain_cache
from fabricpc.experiments.domain_forgetting.runner import (
    RunConfig,
    build_structure,
    fixed_mlm_batches,
    load_base_model,
)
from fabricpc.experiments.forgetting_benchmark.sequential_trainer import params_hash
from fabricpc.graph_initialization import initialize_params
from fabricpc.nodes.encoder_transformer import create_encoder_mlm_model
from fabricpc.training.train_mlm import (
    _loss_and_grad_backprop_mlm_no_update,
    get_graph_param_gradient_pcn_mlm,
    mean_pc_gradients,
)


@dataclass(frozen=True)
class Setting:
    method: str
    eta: float
    alpha: float
    steps: int

    def __post_init__(self) -> None:
        if self.method not in {"alm", "sim", "pc", "spike"}:
            raise ValueError("method must be alm, sim, pc or spike")
        if (
            not math.isfinite(self.eta)
            or self.eta < 0
            or (self.method != "spike" and self.eta == 0)
        ):
            raise ValueError("eta must be finite and positive (zero for spike)")
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha must be finite and nonnegative")
        if self.steps < 1:
            raise ValueError("steps must be positive")
        if self.method in {"pc", "spike"} and self.alpha != 0:
            raise ValueError("pc and spike require alpha=0")


def parse_settings(text: str) -> list[Setting]:
    settings = []
    for item in text.split(","):
        method, eta, alpha, steps = item.split(":")
        settings.append(Setting(method, float(eta), float(alpha), int(steps)))
    if len(set(settings)) != len(settings):
        raise ValueError("duplicate settings")
    return settings


def _alignment(pc: Any, bp: Any) -> dict[str, jax.Array]:
    a, b = jax.tree_util.tree_leaves(pc), jax.tree_util.tree_leaves(bp)
    aa = sum(jnp.vdot(x, x).real for x in a)
    bb = sum(jnp.vdot(x, x).real for x in b)
    ab = sum(jnp.vdot(x, y).real for x, y in zip(a, b, strict=True))
    error = sum(jnp.vdot(x - y, x - y).real for x, y in zip(a, b, strict=True))
    return {
        "pc_norm": jnp.sqrt(aa),
        "bp_norm": jnp.sqrt(bb),
        "cosine": ab / jnp.maximum(jnp.sqrt(aa * bb), 1e-30),
        "norm_ratio": jnp.sqrt(aa / jnp.maximum(bb, 1e-30)),
        "relative_error": jnp.sqrt(error / jnp.maximum(bb, 1e-30)),
    }


def _assess(row: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {k: float(v) for k, v in row.items()}
    finite = all(math.isfinite(v) for v in result.values())
    status = (
        "nonfinite"
        if not finite
        else (
            "zero_bp"
            if result["bp_norm"] <= 1e-12
            else "zero_pc" if result["pc_norm"] <= 1e-30 else "measured"
        )
    )
    result.update(
        status=status,
        passed=(
            status == "measured"
            and result["cosine"] >= 0.95
            and result["relative_error"] <= 0.1
        ),
    )
    for metric in ("cosine", "norm_ratio", "relative_error"):
        if status in {"nonfinite", "zero_bp"}:
            result[metric] = None
    for k, v in list(result.items()):
        if isinstance(v, float) and not math.isfinite(v):
            result[k] = None
    return result


def compare_gradients(pc: Any, bp: Any) -> dict[str, Any]:
    """Apply direction AND magnitude gates; undefined signals never pass."""
    return _assess(_alignment(pc, bp))


@dataclass
class Fixture:
    structure: Any
    params: Any
    batches: list[Any]
    keys: list[Any]
    provenance: dict[str, Any]


def make_fixture(
    kind: str,
    *,
    batch_size: int = 1,
    num_batches: int = 1,
    checkpoint: str = "checkpoints/bert_mini_128.json",
    data_dir: str = "data/domain_forgetting",
    seed: int = 0,
    mupc: str = "off",
    dropout: float = 0.0,
) -> Fixture:
    inference = InferenceSGD(eta_infer=0.01, infer_steps=1)
    if kind == "tiny":
        structure = create_encoder_mlm_model(
            depth=4,
            embed_dim=8,
            mlp_dim=16,
            num_heads=2,
            seq_len=8,
            vocab_size=24,
            inference=inference,
            architecture="bert",
            mupc=mupc,
            dropout_rate=dropout,
            residual_identity=True,
        )
        params = initialize_params(structure, jax.random.PRNGKey(seed))
        stream = np.tile(np.arange(4, 24, dtype=np.int32), batch_size * num_batches * 8)
        special = {"[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[MASK]": 3}
        source = {"fixture": "synthetic-four-block", "seed": seed}
    else:
        config = RunConfig(
            checkpoint=checkpoint,
            data_dir=data_dir,
            domains=("news",),
            output_dir="",
            mode="backprop",
            pc_mupc=mupc,
            dropout_rate=dropout,
            expected_shape={"depth": 4},
        )
        base = load_base_model(config)
        structure = build_structure(base.model_config, config, inference)
        params, special = base.params, base.special_ids
        cache = load_domain_cache(
            data_dir,
            "news",
            tokenizer_json=base.tokenizer_json,
            seq_len=int(base.model_config["seq_len"]),
        )
        stream = cache.train
        source = {
            **base.source,
            "fixture": "bert-mini-news",
            "dataset_manifest_sha256": hashlib.sha256(
                (Path(data_dir) / "news" / "manifest.json").read_bytes()
            ).hexdigest(),
        }
    batches, keys = fixed_mlm_batches(
        stream,
        structure,
        special,
        num_batches=num_batches,
        batch_size=batch_size,
        mask_prob=0.5 if kind == "tiny" else 0.15,
        seed=seed,
    )
    if any(float(jnp.sum(b["loss_mask"])) == 0 for b in batches):
        raise ValueError("a probe batch has no masked targets; choose another seed")
    source["batch_sha256"] = [
        hashlib.sha256(
            b"".join(np.asarray(b[k]).tobytes() for k in sorted(b))
        ).hexdigest()
        for b in batches
    ]
    source["keys"] = [np.asarray(k).tolist() for k in keys]
    return Fixture(structure, params, batches, keys, source)


def make_probe(structure: Any, setting: Setting):
    """Compile a diagnostic which returns only reduced metrics, never updates."""
    forward = "none"
    inference: InferenceBase
    if setting.method in {"alm", "sim"}:
        inference = InferencePCALM(
            eta_infer=setting.eta,
            alpha=setting.alpha,
            infer_steps=setting.steps,
            dual_timing="simultaneous" if setting.method == "sim" else "sequential",
        )
    elif setting.method == "pc":
        inference = InferenceSGD(eta_infer=setting.eta, infer_steps=setting.steps)
    else:
        from fabricpc.core.depth import node_output_depths

        depths = node_output_depths(structure, "longest")
        steps = max(depths.values()) + 1
        inference = InferenceSpikingPrecision(
            eta_infer=0.0, infer_steps=steps, spike_eta=1.0
        )
        forward = "initial"
    structure = structure._replace(config={**structure.config, "inference": inference})
    scale = structure.nodes[structure.task_map["y"]].node_info.node_config.get(
        "output_energy_scale", 1.0
    )

    def probe(params, batch, key):
        grads, metrics, initial, _, final = get_graph_param_gradient_pcn_mlm(
            params, batch, structure, key, forward
        )
        grads = mean_pc_gradients(grads, metrics["num_masked_tokens"])
        grads = jax.tree_util.tree_map(lambda g: g / scale, grads)
        _, bp, _ = _loss_and_grad_backprop_mlm_no_update(params, batch, structure, key)
        modules = {
            name: _alignment(node, bp.nodes[name])
            for name, node in grads.nodes.items()
            if jax.tree_util.tree_leaves(node)
        }
        # Refresh predictions/latent derivatives at the final returned activities.
        clamps = {
            structure.task_map[k]: v
            for k, v in batch.items()
            if k in structure.task_map
        }
        clamps[structure.task_map["y"]] = jax.nn.one_hot(
            batch["y"], structure.nodes[structure.task_map["y"]].node_info.shape[-1]
        )
        # Dropout source nodes are also clamps; recover their actual saved values.
        clamps.update(
            {
                name: state.z_latent
                for name, state in final.nodes.items()
                if structure.nodes[name].node_info.in_degree == 0
            }
        )
        refreshed = InferenceBase.forward_value_and_grad(
            params,
            InferenceBase.zero_grads(params, final, clamps, structure),
            clamps,
            structure,
        )
        residuals = {}
        for name in InferencePCALM.dual_nodes(clamps, structure):
            state = refreshed.nodes[name]
            residuals[name] = {
                "residual_norm": jnp.linalg.norm(state.z_latent - state.z_mu),
                "dual_norm": (
                    jnp.linalg.norm(state.dual)
                    if state.dual is not None
                    else jnp.array(0.0)
                ),
                "latent_gradient_norm": jnp.linalg.norm(state.latent_grad),
            }
        initial_duals = [s.dual for s in initial.nodes.values() if s.dual is not None]
        return {
            "modules": modules,
            "constraints": residuals,
            "effective_infer_steps": jnp.array(inference.config["infer_steps"]),
            "initial_dual_norm": sum(
                (jnp.linalg.norm(d) for d in initial_duals), jnp.array(0.0)
            ),
            "masked_tokens": metrics["num_masked_tokens"],
            "loss": metrics["masked_loss"],
        }

    return jax.jit(probe)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", choices=["tiny", "bert"], default="bert")
    parser.add_argument("--checkpoint", default="checkpoints/bert_mini_128.json")
    parser.add_argument("--data-dir", default="data/domain_forgetting")
    parser.add_argument("--settings", default="alm:.01:.1:22")
    parser.add_argument("--mupc", choices=["off", "jacobian"], default="off")
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-batches", type=int, default=1)
    parser.add_argument("--budget-seconds", type=float, default=300.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    settings = parse_settings(args.settings)
    if args.batch_size < 1 or args.num_batches < 1:
        parser.error("batch size and number of batches must be positive")
    if not math.isfinite(args.budget_seconds) or args.budget_seconds <= 0:
        parser.error("budget must be positive and finite")
    if not 0 <= args.dropout < 1:
        parser.error("dropout must be in [0,1)")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    sources = [Path(__file__), *sorted((root / "fabricpc").rglob("*.py"))]
    manifest = {
        "arguments": {**vars(args), "output": str(args.output)},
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
        "numpy_version": np.__version__,
        "python": sys.version,
        "platform": platform.platform(),
        "devices": [str(d) for d in jax.devices()],
        "x64": jax.config.x64_enabled,
        "budget_policy": "checked between settings/batches; an in-flight JAX call can exceed the limit",
    }
    write_json(args.output / "manifest.json", manifest)
    fixture = make_fixture(
        args.fixture,
        batch_size=args.batch_size,
        num_batches=args.num_batches,
        checkpoint=args.checkpoint,
        data_dir=args.data_dir,
        seed=args.seed,
        mupc=args.mupc,
        dropout=args.dropout,
    )
    before = params_hash(fixture.params)
    fixture.provenance["parameter_dtypes"] = sorted(
        {str(leaf.dtype) for leaf in jax.tree_util.tree_leaves(fixture.params)}
    )
    write_json(args.output / "fixture.json", fixture.provenance)
    records = []
    stopped = False
    for index, setting in enumerate(settings):
        if time.monotonic() - start >= args.budget_seconds:
            stopped = True
            break
        fn = make_probe(fixture.structure, setting)
        for batch_id, (batch, key) in enumerate(
            zip(fixture.batches, fixture.keys, strict=True)
        ):
            if time.monotonic() - start >= args.budget_seconds:
                stopped = True
                break
            print(
                f"setting {index+1}/{len(settings)} {setting}, batch {batch_id}: compiling/evaluating",
                flush=True,
            )
            tick = time.monotonic()
            raw = jax.block_until_ready(fn(fixture.params, batch, key))
            cold = time.monotonic() - tick
            warm = None
            if time.monotonic() - start < args.budget_seconds:
                tick = time.monotonic()
                jax.block_until_ready(fn(fixture.params, batch, key))
                warm = time.monotonic() - tick
            record = {
                "setting": asdict(setting),
                "batch": batch_id,
                "modules": {n: _assess(v) for n, v in raw["modules"].items()},
                "constraints": jax.tree_util.tree_map(float, raw["constraints"]),
                "initial_dual_norm": float(raw["initial_dual_norm"]),
                "effective_infer_steps": int(raw["effective_infer_steps"]),
                "masked_tokens": float(raw["masked_tokens"]),
                "loss": float(raw["loss"]),
                "first_call_seconds": cold,
                "warm_call_seconds": warm,
                "process_peak_rss_bytes": resource.getrusage(
                    resource.RUSAGE_SELF
                ).ru_maxrss
                * (1 if sys.platform == "darwin" else 1024),
            }
            record["diagnostic_finite"] = math.isfinite(record["loss"]) and all(
                math.isfinite(v)
                for row in record["constraints"].values()
                for v in row.values()
            )
            record["gradient_gate_passed"] = record["diagnostic_finite"] and all(
                v["passed"] for v in record["modules"].values()
            )
            records.append(record)
            write_json(args.output / f"record_{index:03d}_{batch_id:03d}.json", record)
            print(
                f"  first={cold:.2f}s warm={warm} gradient_gate={record['gradient_gate_passed']}",
                flush=True,
            )
        # Release compiled executables between settings to bound sweep memory.
        jax.clear_caches()
    after = params_hash(fixture.params)
    report = {
        "records": records,
        "parameter_hash_before": before,
        "parameter_hash_after": after,
        "training_updates": 0,
        "training_ready": False,
        "training_readiness_reason": "requires multi-batch convergence/stability and timing review; gradient gate alone is insufficient",
        "budget_stopped": stopped,
        "elapsed_seconds": time.monotonic() - start,
        "requested_records": len(settings) * args.num_batches,
        "memory_note": "RSS is process-wide high-water memory including compilation; not device allocation or per-setting peak",
    }
    write_json(args.output / "summary.json", report)
    if before != after:
        raise RuntimeError("diagnostic changed parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
