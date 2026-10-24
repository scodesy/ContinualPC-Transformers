"""Canonical benchmark result, JSON/CSV export and console summary.

One :class:`BenchmarkResult` is the single source of truth for a run. It holds
the recorded observations, the protocol they belong to, the Task 1 metrics and
the caller's metadata. Every output is a *view* of that one object:

* ``result.to_dict()`` / :func:`result_to_json`  - the full machine-readable form
* :func:`render_observations_csv`                 - one row per recorded score
* :func:`render_performance_matrix_csv`           - A(i, j), missing cells blank
* :func:`render_metrics_csv`                      - one row per metric
* :func:`format_summary`                          - the console table

Nothing here computes a metric. Metrics are computed once, by
``compute_metrics``, when the result is created; the exporters and the summary
only read ``result.metrics``, so a number cannot differ between the JSON file,
the CSV files and the console.

Saved results are checked on load. The JSON stores the observations (the
canonical data) plus a ``derived`` section (matrix, baseline, pre-task scores
and metrics) for readers who do not want to recompute. When a file is loaded,
the derived section is rebuilt from the observations and compared with what the
file says. A hand-edited number therefore fails loudly instead of being trusted.

JSON layout (schema version 1)::

    {
      "schema_version": 1,
      "observation_schema_version": 1,
      "protocol": {...},          # tasks, metric, direction, schedule flags
      "metadata": {...},          # seed, model init, training budget, ...
      "observations": [...],      # canonical scores
      "derived": {                # recomputed and verified on load
        "performance_matrix": {"task_names": [...], "rows": [[...]]},
        "baseline_scores": {...},
        "pre_task_scores": {...},
        "metrics": {...}
      }
    }

A score that was not measured is ``null`` in the matrix and blank in CSV. It is
never written as 0.

Files written by :func:`export_result` (all in one directory):

* ``observations.csv``
* ``performance_matrix_<metric>.csv``  (metric name made file-name safe)
* ``metrics.csv``
* ``result.json``                      (written last, so its presence means the
  export finished)

Writes are atomic per file (temporary file, then rename), all text is rendered
before the first file is written, and existing files are never overwritten
unless ``overwrite=True``.

The "``result.json`` means finished" rule also holds when overwriting: an old
``result.json`` is deleted before any file is replaced. If the export then
fails part-way, ``result.json`` is absent, so a half-updated folder is never
mistaken for a complete export. The price is that a failed overwrite loses the
previous ``result.json``.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from fabricpc.experiments.forgetting_benchmark.metrics import (
    BenchmarkMetrics,
    compute_metrics,
)
from fabricpc.experiments.forgetting_benchmark.observations import (
    OBSERVATION_SCHEMA_VERSION,
    ObservationStore,
)
from fabricpc.experiments.forgetting_benchmark.protocol import (
    BenchmarkProtocol,
    Direction,
    require_exact_keys,
)
from fabricpc.experiments.forgetting_benchmark.runner import (
    BenchmarkRun,
    _checked_metadata,
)

RESULT_SCHEMA_VERSION = 1

RESULT_JSON_NAME = "result.json"
OBSERVATIONS_CSV_NAME = "observations.csv"
METRICS_CSV_NAME = "metrics.csv"

_RESULT_KEYS = {
    "schema_version",
    "observation_schema_version",
    "protocol",
    "metadata",
    "observations",
    "derived",
}
_DERIVED_KEYS = {
    "performance_matrix",
    "baseline_scores",
    "pre_task_scores",
    "metrics",
}

PathLike = Union[str, "os.PathLike[str]"]


def _check_version(value: object, expected: int, what: str) -> None:
    # bool is a subclass of int, so True would otherwise pass as version 1.
    if isinstance(value, bool) or not isinstance(value, int) or value != expected:
        raise ValueError(
            f"Unsupported {what} {value!r}; this code reads version {expected}."
        )


def _canonical_json(value: Any) -> str:
    """Stable text for comparing two JSON-friendly values exactly.

    Unlike ``==``, this tells ``1`` from ``1.0`` and ``True`` from ``1``.
    """
    return json.dumps(value, sort_keys=True, allow_nan=False)


@dataclass(frozen=True, eq=False)
class BenchmarkResult:
    """The canonical result of one benchmark run.

    Build one with :meth:`from_run` or :meth:`from_store` rather than filling in
    the fields by hand. The constructor still checks that ``metrics`` agrees
    with what the store's observations produce, so a result can never carry
    numbers that disagree with its own data.

    Attributes:
        store: Every recorded observation, together with its protocol.
        metrics: The Task 1 metrics computed from ``store``.
        metadata: JSON-friendly experiment metadata (seed, model
            initialization, training budget, and so on).
    """

    store: ObservationStore
    metrics: BenchmarkMetrics
    metadata: Dict[str, Any]

    def __post_init__(self) -> None:
        if not isinstance(self.store, ObservationStore):
            raise TypeError(f"store must be an ObservationStore, got {self.store!r}.")
        if not isinstance(self.metrics, BenchmarkMetrics):
            raise TypeError(
                f"metrics must be a BenchmarkMetrics, got {self.metrics!r}."
            )
        # Take a private, validated copy so later changes to the caller's dict
        # cannot change the result.
        object.__setattr__(self, "metadata", _checked_metadata(self.metadata))
        if self.metrics != compute_metrics(self.store):
            raise ValueError(
                "metrics do not match the observations in the store; "
                "use BenchmarkResult.from_store to compute them."
            )

    @classmethod
    def from_store(
        cls, store: ObservationStore, metadata: Optional[Mapping[str, Any]] = None
    ) -> BenchmarkResult:
        """Create a result from a store; the metrics are computed here, once."""
        if not isinstance(store, ObservationStore):
            raise TypeError(f"store must be an ObservationStore, got {store!r}.")
        return cls(store=store, metrics=compute_metrics(store), metadata=metadata)

    @classmethod
    def from_run(cls, run: BenchmarkRun) -> BenchmarkResult:
        """Create a result from a finished run (its model state is not kept)."""
        if not isinstance(run, BenchmarkRun):
            raise TypeError(f"run must be a BenchmarkRun, got {run!r}.")
        return cls(store=run.store, metrics=run.metrics, metadata=run.metadata)

    @property
    def protocol(self) -> BenchmarkProtocol:
        return self.store.protocol

    def to_dict(self) -> Dict[str, Any]:
        """The full JSON-friendly form described in the module docstring."""
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
            "protocol": self.protocol.to_dict(),
            "metadata": copy.deepcopy(self.metadata),
            "observations": [o.to_dict() for o in self.store.observations],
            "derived": self._derived(),
        }

    def _derived(self) -> Dict[str, Any]:
        matrix = self.store.performance_matrix()
        return {
            "performance_matrix": {
                "task_names": list(matrix.task_names),
                "rows": [list(row) for row in matrix.rows],
            },
            "baseline_scores": dict(self.store.baseline_scores()),
            "pre_task_scores": dict(self.store.pre_task_scores()),
            "metrics": self.metrics.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> BenchmarkResult:
        """Rebuild a result from :meth:`to_dict` output (for example a JSON file).

        The observations are the source of truth. Everything else is rebuilt
        from them, and the file's ``derived`` section must match the rebuilt
        values exactly; a mismatch means the file was edited or is corrupt.
        """
        require_exact_keys(data, _RESULT_KEYS, "benchmark result")
        _check_version(data["schema_version"], RESULT_SCHEMA_VERSION, "schema_version")
        _check_version(
            data["observation_schema_version"],
            OBSERVATION_SCHEMA_VERSION,
            "observation_schema_version",
        )
        if not isinstance(data["metadata"], dict):
            raise TypeError(
                f"metadata must be a dict, got {type(data['metadata']).__name__}."
            )
        store = ObservationStore.from_dict(
            {
                "schema_version": data["observation_schema_version"],
                "protocol": data["protocol"],
                "observations": data["observations"],
            }
        )
        result = cls.from_store(store, data["metadata"])

        stored = data["derived"]
        require_exact_keys(stored, _DERIVED_KEYS, "derived section")
        rebuilt = result._derived()
        for key in sorted(_DERIVED_KEYS):
            if _canonical_json(stored[key]) != _canonical_json(rebuilt[key]):
                raise ValueError(
                    f"stored {key!r} does not match the values recomputed from "
                    "the observations; the file was edited or is corrupt."
                )
        return result


# ---------------------------------------------------------------------------
# Rendering: every function below reads the result and returns text.
# ---------------------------------------------------------------------------


def _check_result(result: object) -> None:
    if not isinstance(result, BenchmarkResult):
        raise TypeError(f"result must be a BenchmarkResult, got {result!r}.")


def result_to_json(result: BenchmarkResult) -> str:
    """The result as pretty-printed JSON text. NaN and infinity are refused."""
    _check_result(result)
    return json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n"


def _csv_text(rows: List[List[Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerows(rows)
    return buffer.getvalue()


def _cell(value: Optional[Any]) -> str:
    """CSV text for one cell: blank for missing, ``repr`` for floats (exact)."""
    if value is None:
        return ""
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_observations_csv(result: BenchmarkResult) -> str:
    """One row per recorded score: phase, stage, task_name, value."""
    _check_result(result)
    rows: List[List[Any]] = [["phase", "stage", "task_name", "value"]]
    for o in result.store.observations:
        rows.append([o.phase.value, o.stage, o.task_name, _cell(o.value)])
    return _csv_text(rows)


def render_performance_matrix_csv(result: BenchmarkResult) -> str:
    """A(i, j) in raw metric units; an unmeasured cell is blank, never 0.

    Rows are training stages and columns are evaluated tasks. ``stage`` is the
    number of tasks trained, and ``trained_through`` names the last of them.
    """
    _check_result(result)
    matrix = result.store.performance_matrix()
    rows: List[List[Any]] = [["stage", "trained_through", *matrix.task_names]]
    for i, row in enumerate(matrix.rows, start=1):
        rows.append([i, matrix.task_names[i - 1], *[_cell(v) for v in row]])
    return _csv_text(rows)


def render_metrics_csv(result: BenchmarkResult) -> str:
    """One row per metric; an unavailable metric has a blank value and a reason."""
    _check_result(result)
    rows: List[List[Any]] = [
        ["name", "task_name", "status", "value", "reason", "space"]
    ]
    for m in result.metrics.all_results():
        rows.append(
            [
                m.name,
                _cell(m.task_name),
                m.status.value,
                _cell(m.value),
                _cell(m.reason),
                m.space,
            ]
        )
    return _csv_text(rows)


# ---------------------------------------------------------------------------
# Console summary
# ---------------------------------------------------------------------------

_MISSING_MARK = "-"
_MAX_METADATA_CHARS = 80


def _fmt(value: Optional[float]) -> str:
    return _MISSING_MARK if value is None else f"{value:.4f}"


def _aligned_table(header: List[str], rows: List[List[str]]) -> List[str]:
    """Plain-text table: first column left-aligned, the rest right-aligned."""
    widths = [max(len(r[c]) for r in [header, *rows]) for c in range(len(header))]

    def line(cells: List[str]) -> str:
        parts = [cells[0].ljust(widths[0])]
        parts += [cell.rjust(widths[c]) for c, cell in enumerate(cells) if c > 0]
        return "  ".join(parts).rstrip()

    return [line(header), *[line(r) for r in rows]]


def format_summary(result: BenchmarkResult) -> str:
    """A short console report: setup, the matrix A(i, j) and every metric.

    This only reads ``result``; it calls no metric formula, so it cannot
    disagree with the exported files.
    """
    _check_result(result)
    protocol = result.protocol
    matrix = result.store.performance_matrix()
    higher = protocol.metric_direction is Direction.HIGHER_IS_BETTER
    direction_text = "higher is better" if higher else "lower is better"

    lines = [
        f"Forgetting benchmark - metric: {protocol.metric_name} ({direction_text})",
        f"Tasks (training order): {' -> '.join(protocol.task_names)}",
        "Forward transfer: "
        + ("measured" if protocol.measure_forward_transfer else "not measured")
        + f"; optimizer state: {protocol.optimizer_state_policy}",
        "",
        "Performance matrix A(i, j)  "
        f"(row = trained through, column = evaluated task, '{_MISSING_MARK}' = not measured)",
    ]
    table_rows = [
        [matrix.task_names[i - 1], *[_fmt(v) for v in row]]
        for i, row in enumerate(matrix.rows, start=1)
    ]
    lines += _aligned_table(["trained through", *matrix.task_names], table_rows)

    lines += ["", "Metrics"]
    metric_rows = []
    for m in result.metrics.all_results():
        label = m.name if m.task_name is None else f"{m.name} [{m.task_name}]"
        shown = _fmt(m.value) if m.available else f"unavailable ({m.reason})"
        metric_rows.append((label, shown))
    label_width = max(len(label) for label, _ in metric_rows)
    lines += [f"  {label.ljust(label_width)}  {shown}" for label, shown in metric_rows]

    lines += [
        "",
        "Forgetting, backward and forward transfer are sign-aligned: positive "
        "forgetting = degradation,",
        "negative backward transfer = net loss on earlier tasks, positive forward "
        "transfer = helpful.",
    ]
    if not higher:
        lines.append(
            "Scores were multiplied by -1 for those metrics because lower is better; "
            "final_average_performance is in raw units."
        )

    if result.metadata:
        lines += ["", "Metadata"]
        for key, value in result.metadata.items():
            text = json.dumps(value, sort_keys=True)
            if len(text) > _MAX_METADATA_CHARS:
                text = text[: _MAX_METADATA_CHARS - 3] + "..."
            lines.append(f"  {key}: {text}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------


def _safe_file_stem(name: str) -> str:
    """Make a metric name safe for a file name: 'val/acc' -> 'val_acc'."""
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._-")
    return stem or "metric"


def _atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so a reader never sees a half-written file.

    The text goes to a temporary file in the same directory, is flushed to disk,
    and is then renamed over the target. On any failure the temporary file is
    removed and an existing target is left untouched.
    """
    fd, tmp_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_name, 0o644)
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def export_result(
    result: BenchmarkResult, directory: PathLike, *, overwrite: bool = False
) -> Dict[str, Path]:
    """Write ``result.json`` and the three CSV files into ``directory``.

    Args:
        result: The result to export.
        directory: Target folder; created if missing.
        overwrite: If False (default), refuse when any target file already
            exists, before writing anything. If True, an existing
            ``result.json`` is removed first, so that if the export fails
            part-way the folder has no ``result.json`` rather than a stale one.

    Returns:
        The written paths, keyed by ``observations_csv``,
        ``performance_matrix_csv``, ``metrics_csv`` and ``result_json``.

    Raises:
        FileExistsError: A target file exists and ``overwrite`` is False.
        NotADirectoryError: ``directory`` exists and is not a folder.
    """
    _check_result(result)
    if not isinstance(overwrite, bool):
        raise TypeError(f"overwrite must be True or False, got {overwrite!r}.")
    folder = Path(directory)

    # Render everything first: a rendering error must not leave a partial export.
    stem = _safe_file_stem(result.protocol.metric_name)
    # result.json is last so that its presence means the export finished.
    files = {
        "observations_csv": (
            folder / OBSERVATIONS_CSV_NAME,
            render_observations_csv(result),
        ),
        "performance_matrix_csv": (
            folder / f"performance_matrix_{stem}.csv",
            render_performance_matrix_csv(result),
        ),
        "metrics_csv": (folder / METRICS_CSV_NAME, render_metrics_csv(result)),
        "result_json": (folder / RESULT_JSON_NAME, result_to_json(result)),
    }

    if folder.exists() and not folder.is_dir():
        raise NotADirectoryError(f"{folder} exists and is not a directory.")
    existing = [path.name for path, _ in files.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            f"refusing to overwrite existing files in {folder}: {existing}. "
            "Pass overwrite=True to replace them."
        )

    folder.mkdir(parents=True, exist_ok=True)
    # A leftover result.json from an earlier export would claim this export
    # finished even if a later write fails, so remove it before replacing anything.
    files["result_json"][0].unlink(missing_ok=True)
    for path, text in files.values():
        _atomic_write_text(path, text)
    return {key: path for key, (path, _) in files.items()}


def _reject_constant(name: str) -> Any:
    raise ValueError(f"invalid JSON constant {name}; scores must be finite numbers.")


def _reject_duplicate_keys(pairs: List[Any]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r} in JSON object.")
        result[key] = value
    return result


def load_result(path: PathLike) -> BenchmarkResult:
    """Read a ``result.json`` written by :func:`export_result`, verifying it.

    Raises ``ValueError`` for malformed JSON, NaN or infinity, duplicate keys,
    an unknown schema version, an unscheduled or conflicting observation, or a
    ``derived`` section that disagrees with the observations.
    """
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    return BenchmarkResult.from_dict(data)
