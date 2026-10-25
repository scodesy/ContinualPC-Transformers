"""
Forgetting benchmark demo: sequential learning with real FabricPC training.

A small predictive-coding transformer learns a sequence of synthetic "languages"
one after another. Task ``stepK`` is "count upward by K": each token is the
previous token plus K (modulo the vocabulary size), and 10% of the tokens are
replaced by a random token so that every sequence is a different noisy sample.
Because the tasks give conflicting answers to the same input token, learning
``step2`` after ``step1`` overwrites what the model knew about ``step1``. That
is catastrophic forgetting, and the benchmark measures it.

The demo uses no dataset download and runs on CPU in a minute or two. The data
is synthetic, so treat the numbers as an illustration of the benchmark rather
than a scientific result.

What this file shows (see docs/user_guides/17_continual_forgetting_benchmark.md):

1. ``make_task_data``   - one ``TaskData`` (train loader + fixed held-out loader)
                          per task.
2. ``build_model``      - any FabricPC autoregressive graph works.
3. ``BenchmarkProtocol`` - task order, metric, direction, forward-transfer flag.
4. ``AutoregressiveAdapter`` + ``run_autoregressive_benchmark`` - run the tasks
   in order, evaluating after every stage.
5. ``BenchmarkResult``  - print the summary and export JSON/CSV.

Usage:
    python examples/forgetting_benchmark_demo.py
    python examples/forgetting_benchmark_demo.py --num_tasks 2 --num_epochs 30
    python examples/forgetting_benchmark_demo.py --out results/cl_demo --overwrite
"""

from jax_setup import set_jax_flags_before_importing_jax

set_jax_flags_before_importing_jax()

import argparse
from typing import Any, Dict, Optional, Sequence, Tuple

import jax
import numpy as np
import optax

from fabricpc.core.activations import GeluActivation, SoftmaxActivation
from fabricpc.core.energy import CrossEntropyEnergy
from fabricpc.core.inference import InferenceSGDNormClip
from fabricpc.core.initializers import NormalInitializer
from fabricpc.core.mupc import MuPCConfig
from fabricpc.core.topology import Edge
from fabricpc.experiments.forgetting_benchmark import (
    BenchmarkProtocol,
    BenchmarkResult,
    Direction,
    export_result,
    format_summary,
)
from fabricpc.experiments.forgetting_benchmark.adapters import (
    AutoregressiveAdapter,
    TaskData,
    run_autoregressive_benchmark,
)
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import FeedforwardStateInit, initialize_params
from fabricpc.nodes import (
    EmbeddingNode,
    IdentityNode,
    Linear,
    SkipConnection,
    TransformerBlock,
)

jax.config.update("jax_default_prng_impl", "threefry2x32")

NOISE_PROBABILITY = 0.1


# --- 1. Data: one TaskData (training loader + held-out evaluation loader) per task


class ArrayLoader:
    """Yields ``{"x": tokens, "y": next_tokens}`` batches from fixed arrays.

    ``train_autoregressive`` and ``evaluate_autoregressive`` need a loader with
    ``len()`` and iteration over dict batches of integer token ids. The order is
    fixed, which is what a held-out evaluation loader must do: every evaluation
    of a task has to see exactly the same batches. ``shuffle = False`` says so
    explicitly, and the benchmark rejects a loader that declares ``shuffle=True``
    for evaluation.
    """

    shuffle = False

    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int):
        if len(x) != len(y):
            raise ValueError("x and y must have the same number of sequences.")
        if len(x) < batch_size:
            raise ValueError(
                f"{len(x)} sequences are fewer than one batch of {batch_size}."
            )
        self._x, self._y, self._batch_size = x, y, batch_size

    def __len__(self) -> int:
        return len(self._x) // self._batch_size  # incomplete last batch dropped

    def __iter__(self):
        for i in range(len(self)):
            window = slice(i * self._batch_size, (i + 1) * self._batch_size)
            yield {"x": self._x[window], "y": self._y[window]}


def make_sequences(
    step: int,
    num_sequences: int,
    vocab_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Noisy "count up by ``step``" sequences as (inputs, next-token targets)."""
    tokens = np.zeros((num_sequences, seq_len + 1), dtype=np.int32)
    tokens[:, 0] = rng.integers(0, vocab_size, num_sequences)
    for t in range(seq_len):
        nxt = (tokens[:, t] + step) % vocab_size
        noisy = rng.random(num_sequences) < NOISE_PROBABILITY
        nxt = np.where(noisy, rng.integers(0, vocab_size, num_sequences), nxt)
        tokens[:, t + 1] = nxt
    return tokens[:, :-1], tokens[:, 1:]


def make_task_data(
    step: int,
    task_index: int,
    seed: int,
    vocab_size: int,
    seq_len: int,
    batch_size: int,
    train_sequences: int,
    eval_sequences: int,
) -> TaskData:
    """Training data and a fixed held-out evaluation set for one task.

    Training and evaluation use different random streams, so the evaluation
    sequences are new samples of the same rule. Both depend only on
    ``(seed, task_index)``, so the data is identical on every run.
    """
    train_rng = np.random.default_rng([seed, task_index, 0])
    eval_rng = np.random.default_rng([seed, task_index, 1])
    x_train, y_train = make_sequences(
        step, train_sequences, vocab_size, seq_len, train_rng
    )
    x_eval, y_eval = make_sequences(step, eval_sequences, vocab_size, seq_len, eval_rng)
    return TaskData(
        train_loader=ArrayLoader(x_train, y_train, batch_size),
        eval_loader=ArrayLoader(x_eval, y_eval, batch_size),
    )


# --- 2. Model: a small autoregressive predictive-coding transformer


def build_model(
    rng_key: jax.Array,
    vocab_size: int,
    seq_len: int,
    embed_dim: int,
    num_heads: int,
    infer_steps: int,
    eta_infer: float = 0.1,
):
    """One embedding, one transformer block with a skip, one softmax output."""
    token_input = IdentityNode(shape=(seq_len,), name="input")
    embed = EmbeddingNode(
        shape=(seq_len, embed_dim),
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        weight_init=NormalInitializer(std=1.0),
        name="embed",
    )
    mask = IdentityNode(shape=(1, seq_len, seq_len), name="mask")
    block = TransformerBlock(
        shape=(seq_len, embed_dim),
        num_heads=num_heads,
        ff_dim=2 * embed_dim,
        internal_activation=GeluActivation(),
        rope_theta=500.0,
        name="transformer_0",
    )
    skip = SkipConnection(shape=(seq_len, embed_dim), name="skip_0")
    output = Linear(
        shape=(seq_len, vocab_size),
        activation=SoftmaxActivation(),
        energy=CrossEntropyEnergy(),
        weight_init=NormalInitializer(std=np.sqrt(1.0 / embed_dim)),
        name="output",
    )
    edges = [
        Edge(source=token_input, target=embed.slot("in")),
        Edge(source=embed, target=block.slot("in")),
        Edge(source=mask, target=block.slot("mask")),
        Edge(source=embed, target=skip.slot("in")),
        Edge(source=block, target=skip.slot("in")),
        Edge(source=skip, target=output.slot("in")),
    ]
    structure = graph(
        nodes=[token_input, embed, mask, block, skip, output],
        edges=edges,
        task_map=TaskMap(x=token_input, y=output, causal_mask=mask),
        graph_state_initializer=FeedforwardStateInit(),
        inference=InferenceSGDNormClip(
            eta_infer=eta_infer, infer_steps=infer_steps, max_norm=5.0, latent_decay=0.0
        ),
        scaling=MuPCConfig(include_output=False),
    )
    return structure, initialize_params(structure, rng_key)


# --- 3-5. Protocol, run, result


def run_demo(
    num_tasks: int = 3,
    num_epochs: float = 60.0,
    learning_rate: float = 3e-3,
    seed: int = 0,
    vocab_size: int = 8,
    seq_len: int = 16,
    batch_size: int = 32,
    train_sequences: int = 256,
    eval_sequences: int = 64,
    embed_dim: int = 32,
    num_heads: int = 2,
    infer_steps: int = 6,
    measure_forward_transfer: bool = True,
) -> BenchmarkResult:
    """Train ``step1 -> step2 -> ...`` and return the benchmark result."""
    if not 2 <= num_tasks < vocab_size:
        raise ValueError(
            f"num_tasks must be between 2 and vocab_size - 1 ({vocab_size - 1}) so "
            f"every task has its own nonzero step; got {num_tasks}."
        )
    steps = list(range(1, num_tasks + 1))
    task_names = tuple(f"step{k}" for k in steps)

    # One TaskData per task.
    tasks = {
        name: make_task_data(
            step,
            index,
            seed,
            vocab_size,
            seq_len,
            batch_size,
            train_sequences,
            eval_sequences,
        )
        for index, (name, step) in enumerate(zip(task_names, steps))
    }

    # The model and optimizer. The same optimizer object is reused for every
    # task, but its state restarts at the start of each task (reset_each_task).
    master_key = jax.random.PRNGKey(seed)
    model_key, run_key = jax.random.split(master_key)
    structure, params = build_model(
        model_key, vocab_size, seq_len, embed_dim, num_heads, infer_steps
    )
    optimizer = optax.chain(
        optax.clip_by_global_norm(1.0), optax.adamw(learning_rate, weight_decay=0.0)
    )
    train_config = {"num_epochs": num_epochs, "use_causal_mask": True}

    # The protocol says what is measured; the adapter says how FabricPC is driven.
    protocol = BenchmarkProtocol(
        task_names=task_names,
        metric_name="accuracy",
        metric_direction=Direction.HIGHER_IS_BETTER,
        measure_forward_transfer=measure_forward_transfer,
    )
    adapter = AutoregressiveAdapter(
        structure,
        optimizer,
        tasks,
        train_config,
        metric_key="accuracy",
        rng_key=run_key,
    )

    # Everything needed to reproduce or compare the run goes in the metadata.
    metadata: Dict[str, Any] = {
        "seed": seed,
        "model_init": "random initialization from the seed (no pretrained weights)",
        "task_rule": "token[t+1] = (token[t] + K) % vocab_size, "
        f"{int(NOISE_PROBABILITY * 100)}% random tokens; task stepK uses K",
        "data": {
            "vocab_size": vocab_size,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "train_sequences": train_sequences,
            "eval_sequences": eval_sequences,
            "noise_probability": NOISE_PROBABILITY,
        },
        "model": {
            "embed_dim": embed_dim,
            "num_heads": num_heads,
            "ff_dim": 2 * embed_dim,
            "num_blocks": 1,
            "infer_steps": infer_steps,
            "eta_infer": 0.1,
        },
        "optimizer": {
            "name": "adamw",
            "learning_rate": learning_rate,
            "weight_decay": 0.0,
            "clip_by_global_norm": 1.0,
        },
        "training": {"num_epochs_per_task": num_epochs, "use_causal_mask": True},
        "jax": {"version": jax.__version__, "backend": jax.default_backend()},
    }

    run = run_autoregressive_benchmark(protocol, adapter, params, metadata)
    return BenchmarkResult.from_run(run)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forgetting benchmark demo with real FabricPC training."
    )
    parser.add_argument("--num_tasks", type=int, default=3, help="Tasks (2 to 7)")
    parser.add_argument(
        "--num_epochs", type=float, default=60.0, help="Epochs per task"
    )
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument(
        "--no_forward_transfer",
        action="store_true",
        help="Skip the extra evaluations that forward transfer needs",
    )
    parser.add_argument("--out", metavar="DIR", help="Export JSON and CSV files here")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace existing files in --out"
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    result = run_demo(
        num_tasks=args.num_tasks,
        num_epochs=args.num_epochs,
        learning_rate=args.lr,
        seed=args.seed,
        measure_forward_transfer=not args.no_forward_transfer,
    )
    paths = (
        export_result(result, args.out, overwrite=args.overwrite) if args.out else None
    )
    print(format_summary(result))
    if paths:
        print("Wrote:")
        for path in paths.values():
            print(f"  {path}")


if __name__ == "__main__":
    main()
