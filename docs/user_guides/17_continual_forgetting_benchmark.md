# Continual Forgetting Benchmark

Train a model on a sequence of tasks `T1 -> T2 -> ... -> TN` and measure how much it forgets the earlier ones. The benchmark lives in `fabricpc.experiments.forgetting_benchmark`. It follows one fixed protocol, so results from different task sequences and metrics are reported the same way.

This guide covers:

1. [What is measured](#what-is-measured)
2. [Try it in two minutes](#try-it-in-two-minutes)
3. [Add and benchmark your own task sequence](#add-and-benchmark-your-own-task-sequence)
4. [Benchmark a model that is not trained with FabricPC](#benchmark-a-model-that-is-not-trained-with-fabricpc)
5. [Reading the results](#reading-the-results)
6. [Reproducibility checklist](#reproducibility-checklist)
7. [Limitations](#limitations)

## What is measured

After training each task `Ti`, the benchmark scores the model on every task learned so far (`T1 ... Ti`) using a fixed held-out evaluation set per task. The scores form the performance matrix `A(i, j)`:

> `A(i, j)` = score on task `Tj` after training has finished through task `Ti`.

Rows are training stages, columns are evaluated tasks. Cells above the diagonal were never measured and stay **missing**; they are never treated as 0.

| Training completed | T1 | T2 | T3 |
|--------------------|------|------|------|
| after T1 | 0.80 | – | – |
| after T2 | 0.75 | 0.85 | – |
| after T3 | 0.60 | 0.78 | 0.90 |

From this matrix the benchmark computes (higher-is-better form; `N` is the number of tasks):

| Metric | Formula | Example above |
|--------|---------|---------------|
| Per-task forgetting `F(j)` | `max(A(k, j) for k = j..N-1) - A(N, j)` | `F(1) = max(0.80, 0.75) - 0.60 = 0.20` |
| Average forgetting | mean of `F(j)` for `j = 1..N-1` | `(0.20 + 0.07) / 2 = 0.135` |
| Final average performance | mean of `A(N, j)` for `j = 1..N` (called **ACC** when the metric is accuracy) | `0.76` |
| Backward transfer (BWT) | mean of `A(N, j) - A(j, j)` for `j = 1..N-1` | `-0.135` |
| Forward transfer (FWT) | mean of `A(j-1, j) - B(j)` for `j = 2..N`, where `B(j)` is the initial model's score on `Tj` | needs extra evaluations |

Forgetting is not clamped at zero: a negative value means the task ended better than it ever was before the last stage.

**Metric direction.** Every protocol states whether the metric is higher-is-better (accuracy) or lower-is-better (perplexity, loss). For lower-is-better metrics, scores are multiplied by -1 before the formulas above are applied, so the sign always means the same thing: positive forgetting is degradation, negative BWT is net loss on earlier tasks, positive FWT is helpful transfer. The final average is a level, not a change, so it is reported in the metric's own units.

A metric whose inputs were not measured is reported as **unavailable with a reason** (never as 0, and never averaged over a subset). With a single task, only the final average performance exists.

## Try it in two minutes

No model and no data are needed for the first command. It runs the worked example above through the real runner and prints the summary:

```bash
python -m fabricpc.experiments.forgetting_benchmark demo
python -m fabricpc.experiments.forgetting_benchmark demo --out results/demo   # also writes JSON and CSV
python -m fabricpc.experiments.forgetting_benchmark show results/demo/result.json
```

The second command trains a real predictive-coding transformer on synthetic tasks (about a minute or two on CPU):

```bash
python examples/forgetting_benchmark_demo.py
python examples/forgetting_benchmark_demo.py --num_tasks 2 --num_epochs 30 --out results/cl_demo
```

The tasks are "count upward by K" sequences. They give conflicting answers to the same input token, so each new task overwrites the previous one and the matrix shows strong forgetting. Read `examples/forgetting_benchmark_demo.py` next; it is the template for the section below.

## Add and benchmark your own task sequence

You need four things: data for each task, a model, a protocol, and a run.

### 1. Make one `TaskData` per task

A task has a training loader and a held-out evaluation loader. `train_autoregressive` and `evaluate_autoregressive` expect a loader that

- supports `len()`,
- yields dict batches `{"x": token_ids, "y": next_token_ids}` of integer ids,
- for evaluation: yields **the same batches in the same order on every pass**.

```python
from fabricpc.experiments.forgetting_benchmark.adapters import TaskData


class ArrayLoader:
    shuffle = False  # say so: the benchmark rejects an evaluation loader with shuffle=True

    def __init__(self, x, y, batch_size):
        self.x, self.y, self.batch_size = x, y, batch_size

    def __len__(self):
        return len(self.x) // self.batch_size

    def __iter__(self):
        for i in range(len(self)):
            window = slice(i * self.batch_size, (i + 1) * self.batch_size)
            yield {"x": self.x[window], "y": self.y[window]}


tasks = {
    "news":  TaskData(train_loader=ArrayLoader(x_news, y_news, 32),
                      eval_loader=ArrayLoader(x_news_test, y_news_test, 32)),
    "legal": TaskData(train_loader=ArrayLoader(x_legal, y_legal, 32),
                      eval_loader=ArrayLoader(x_legal_test, y_legal_test, 32)),
}
```

Notes:

- **Held-out means held out.** The evaluation set must not appear in the task's training data, and it must not change between stages. The benchmark scores each task with the same loader every time.
- The built-in `CharDataLoader` yields `(x, y)` tuples. Wrap it so it yields `{"x": x, "y": y}`; `examples/transformer_demo.py` shows a small wrapper (`_IndexLoader`).
- The benchmark can check only what a loader declares. It rejects `shuffle=True` and loaders with no batches, but it cannot verify that a loader without a `shuffle` attribute is deterministic. That is your responsibility.

### 2. Build the model

Use any FabricPC autoregressive graph (the same `structure` and `params` you would pass to `train_autoregressive`). `build_model` in the example is a complete, small one. The initial `params` are the starting point of `T1`. They can be random or pretrained; say which in the metadata.

### 3. Choose the protocol

```python
import optax
from fabricpc.experiments.forgetting_benchmark import BenchmarkProtocol, Direction

protocol = BenchmarkProtocol(
    task_names=("news", "legal"),             # training order: T1 first
    metric_name="perplexity",                 # must match the adapter's metric_key
    metric_direction=Direction.LOWER_IS_BETTER,
    measure_forward_transfer=False,           # True adds the evaluations FWT needs
)
```

- **Task order matters.** `task_names` is the training order and is recorded with the result. Different orders can give different forgetting.
- `metric_name` must be one of the keys returned by `evaluate_autoregressive`: `"accuracy"`, `"perplexity"` or `"loss"`. For these three, the direction is checked, so labeling perplexity as higher-is-better raises an error.
- `measure_forward_transfer=True` also scores the initial model on every future task (`B(j)`) and scores each task right before it is trained (`A(j-1, j)`). It costs extra evaluations but is the only way to get FWT.
- `optimizer_state_policy` is `"reset_each_task"` and is the only supported value (see [Limitations](#limitations)).

### 4. Run it

```python
import jax
from fabricpc.experiments.forgetting_benchmark import BenchmarkResult, export_result, format_summary
from fabricpc.experiments.forgetting_benchmark.adapters import (
    AutoregressiveAdapter,
    run_autoregressive_benchmark,
)

structure, params = build_model(...)          # step 2
optimizer = optax.adamw(1e-3)
adapter = AutoregressiveAdapter(
    structure,
    optimizer,
    tasks,                                   # step 1
    {"num_epochs": 3, "use_causal_mask": True},   # passed to train_autoregressive
    metric_key="perplexity",
    rng_key=jax.random.PRNGKey(0),
)

run = run_autoregressive_benchmark(
    protocol,
    adapter,
    params,
    metadata={                               # record everything needed to reproduce the run
        "seed": 0,
        "model_init": "random",
        "optimizer": {"name": "adamw", "learning_rate": 1e-3},
    },
)
result = BenchmarkResult.from_run(run)
print(format_summary(result))
export_result(result, "results/news_then_legal")
```

`metadata` must contain only plain JSON values (dicts, lists, strings, numbers, booleans, `None`). Anything else, including NaN, is rejected before training starts, with the path of the offending value in the message. The adapter adds an `"adapter"` entry describing itself, so do not use that key.

If training or evaluation fails midway, the run stops with `BenchmarkRunError`. It names the stage, task and phase, and keeps everything recorded so far in `error.partial_store`. No result is returned for an incomplete run. A NaN score also stops the run.

## Benchmark a model that is not trained with FabricPC

The runner only needs two plain functions, so any trainer works:

```python
from fabricpc.experiments.forgetting_benchmark import (
    BenchmarkProtocol, BenchmarkResult, Direction, run_benchmark,
)

protocol = BenchmarkProtocol(("A", "B"), "accuracy", Direction.HIGHER_IS_BETTER)


def train_fn(state, task_name, stage):
    """Train on one task starting from `state`; return the updated state."""
    return my_train(state, task_name)


def eval_fn(state, task_name):
    """Score `state` on the task's fixed held-out data; return one number."""
    return my_evaluate(state, task_name)


run = run_benchmark(protocol, train_fn, eval_fn, initial_state=my_initial_state,
                    metadata={"seed": 0})
result = BenchmarkResult.from_run(run)
```

The state returned by one `train_fn` call is passed to the next, so parameters always carry across tasks. `train_fn` must return the new state, not `None`. Optimizer state is up to your `train_fn`; the protocol records `reset_each_task`, so start every call with a fresh optimizer state to match it.

## Reading the results

Everything is available programmatically and as files.

```python
matrix = result.store.performance_matrix()    # A(i, j); matrix.get(i, j) is None if unmeasured
matrix.get(3, 1)                              # score on T1 after training through T3

for m in result.metrics.all_results():        # forgetting per task, averages, BWT, FWT
    print(m.name, m.task_name, m.value if m.available else m.reason)

result.metadata                               # what you passed in
result.to_dict()                              # the full JSON-friendly form
```

`export_result(result, folder)` writes:

| File | Contents |
|------|----------|
| `result.json` | Observations, protocol, metadata and the derived matrix and metrics. Written last, so its presence means the export finished. |
| `observations.csv` | One row per recorded score: `phase, stage, task_name, value`. |
| `performance_matrix_<metric>.csv` | `A(i, j)` in raw metric units. Unmeasured cells are blank. |
| `metrics.csv` | One row per metric with `status`, `value`, `reason` and `space` (`raw` or `normalized`). |

Existing files are never overwritten unless you pass `overwrite=True`. Load a saved result with `load_result("results/.../result.json")`. Loading rebuilds the matrix and metrics from the observations and compares them with the file, so an edited number is rejected.

Observation phases in `observations.csv`: `post_task` cells form the matrix; `baseline` is `B(j)` (initial model, stage 0); `pre_task` is `A(j-1, j)` (the score just before training `Tj`). The last two exist only when forward transfer is measured and stay separate from the matrix.

## Reproducibility checklist

Results from different experiments are comparable only if these match. The benchmark records the first set for you; put the rest in the metadata.

Recorded automatically: task order, number of tasks, metric and direction, whether forward transfer was measured, the optimizer-state policy, the evaluation configuration, and every score.

Put in `metadata`: the random seed; how the model was initialized (random or a named checkpoint); the optimizer and learning rate (the adapter cannot see them); the training budget (epochs, batch size); and the definition and size of each evaluation set.

Compare results only when the task order, the number of tasks, the evaluation sets, the metric definitions and the training budget are the same.

## Limitations

- **Optimizer state resets for every task.** `train_autoregressive` creates a fresh optimizer state on each call and does not return it, so the only supported policy is `reset_each_task`. Learning-rate schedules therefore also restart for each task. Asking for another policy raises an error.
- **Single device.** The adapter has been exercised on one device. The multi-device path of `train_autoregressive` is not covered by the benchmark tests.
- **Failed export.** `export_result` deletes an old `result.json` before overwriting, so a half-finished export is never mistaken for a complete one. The four files are not replaced as one atomic operation, and a failed overwrite loses the previous `result.json`. The result object is still in memory, so call `export_result` again.
- **Deterministic evaluation is the caller's responsibility** for loaders that do not declare `shuffle` (see step 1).
