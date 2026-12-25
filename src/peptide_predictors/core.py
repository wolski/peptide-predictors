"""Shared validation, artifact verification and Arrow results."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .parallelism import apply_torch_threads, thread_counts, thread_scope
from .registry import MODELS, verify

AA = r"[ACDEFGHIKLMNPQRSTVWY]"
TOKEN = re.compile(rf"({AA})(?:\[UNIMOD:([1-9][0-9]*)\])?")
FORM = re.compile(rf"(?:\[UNIMOD:([1-9][0-9]*)\]-)?((?:{TOKEN.pattern})+)")
STANDARD_MODS = {("C", 4), ("M", 35)}


@dataclass(frozen=True)
class Peptide:
    sequence: str
    mods: dict[int, int]
    nterm: int

    @classmethod
    def parse(cls, text: str) -> Peptide:
        if not isinstance(text, str) or not (match := FORM.fullmatch(text)):
            raise ValueError(
                f"unsupported peptidoform {text!r}, expected uppercase residues with [UNIMOD:id]"
            )
        tokens = TOKEN.findall(match[2])
        return cls(
            "".join(aa for aa, _ in tokens),
            {i: int(m) for i, (_, m) in enumerate(tokens) if m},
            int(match[1] or 0),
        )

    def validate(self, *, max_length, mods=STANDARD_MODS, nterm=(), require_cam=True):
        if not 2 <= len(self.sequence) <= max_length:
            raise ValueError(f"expected 2-{max_length} residues")
        if self.nterm and self.nterm not in nterm:
            raise ValueError(f"unsupported N-terminal UNIMOD:{self.nterm}")
        for i, aa in enumerate(self.sequence):
            mod = self.mods.get(i)
            if mod and (aa, mod) not in mods:
                raise ValueError(f"unsupported {aa}[UNIMOD:{mod}] at position {i + 1}")
            if require_cam and aa == "C" and mod != 4:
                raise ValueError(f"expected C[UNIMOD:4] at position {i + 1}")


def check_charge(value, maximum):
    if type(value) is not int or not 1 <= value <= maximum:
        raise ValueError(f"charge must be an integer from 1 to {maximum}")


def check_nce(value: float, low: float = 0, high: float = 100) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or not low < value < high:
        raise ValueError(f"nce must be finite and strictly between {low} and {high}")


def _length_order(adapter, peptides, policy="auto"):
    threshold = getattr(adapter, "sort_by_length_above", None)
    if policy == "always":
        threshold = 0
    if policy == "never" or threshold is None:
        return None
    lengths = np.fromiter((len(p.sequence) for p in peptides), dtype=np.intp, count=len(peptides))
    if lengths.max() <= threshold or np.all(lengths[:-1] <= lengths[1:]):
        return None
    return np.argsort(lengths, kind="stable")


Prepared = tuple[list[dict[str, Any]], list[Peptide]]


def run(
    table: pa.Table,
    adapter: Any,
    model_dir: str | Path | None,
    batch_size: int,
    *,
    task: str | None = None,
) -> pa.Table:
    """Validate the complete request before opening weights or loading a runtime."""
    prepared = validate(table, adapter, batch_size)
    tasks = MODELS[adapter.name]["tasks"]
    # A fitted spline uses the model's MS2 adapter at each energy.
    task = task or tasks[0]
    if task == "splines" and task not in tasks:
        task = "ms2"
    count = thread_counts({task: adapter.name}, None)[task]
    return execute(
        table, adapter, batch_size, prepared, verify(adapter.name, model_dir), threads=count
    )


def validate(table: pa.Table, adapter: Any, batch_size: int) -> Prepared:
    """Validate a single task before any of the configured models are opened."""
    if not isinstance(table, pa.Table):
        raise TypeError("input must be a pyarrow.Table")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if not len(table):
        raise ValueError("empty input")
    columns = ("id", "peptidoform", *adapter.fields)
    for field in columns:
        if table.column_names.count(field) != 1:
            raise ValueError(f"expected one {field!r} column")
    ids = table["id"]
    if not (
        pa.types.is_string(ids.type)
        or pa.types.is_large_string(ids.type)
        or pa.types.is_integer(ids.type)
    ):
        raise ValueError("expected string or integer id")
    rows = table.select(columns).to_pylist()
    seen = set()
    peptides = []
    errors = []
    for index, row in enumerate(rows):
        key = row["id"]
        try:
            if key is None or (isinstance(key, str) and not key.strip()) or key in seen:
                raise ValueError("empty or duplicate id")
            seen.add(key)
            peptide = Peptide.parse(row["peptidoform"])
            adapter.validate(peptide, row)
            peptides.append(peptide)
        except ValueError as exc:
            errors.append(f"row {index + 1}, id={key!r}: {exc}")
    if errors:
        raise ValueError("\n".join(errors))

    return rows, peptides


def predict_batches(
    table: pa.Table,
    adapter: Any,
    batch_size: int,
    prepared: Prepared,
    path: Path,
    order: np.ndarray | None,
    threads: int,
) -> Iterator[pa.Table]:
    """Load a verified model once and yield complete precursor groups."""
    rows, peptides = prepared
    ids = table["id"]
    if order is not None:
        peptides = [peptides[i] for i in order]
        rows = [rows[i] for i in order]
        ids = ids.take(order)

    with thread_scope(threads), adapter.open(path) as infer:
        apply_torch_threads(threads)
        for i in range(0, len(rows), batch_size):
            batch = slice(i, i + batch_size)
            result = adapter.predict(infer, peptides[batch], rows[batch], ids.slice(i, batch_size))
            yield result


def execute(
    table: pa.Table,
    adapter: Any,
    batch_size: int,
    prepared: Prepared,
    verified: tuple[Path, dict[str, str]],
    sort_by_length: str = "auto",
    transform: Callable[[pa.Table], pa.Table] | None = None,
    *,
    threads: int,
) -> pa.Table:
    """Execute a validated task with its verified weights."""
    path, members = verified
    order = _length_order(adapter, prepared[1], sort_by_length)
    batches = predict_batches(table, adapter, batch_size, prepared, path, order, threads)
    results = [transform(batch) if transform else batch for batch in batches]
    info = {
        "model": adapter.name,
        "schema_version": "1",
        "threads": str(threads),
        "model_version": MODELS[adapter.name]["version"],
        "source": MODELS[adapter.name]["source"],
        "validation": MODELS[adapter.name]["validation"],
        "weights": json.dumps(members, sort_keys=True),
        **adapter.metadata,
    }
    output = pa.concat_tables(results)
    if order is not None:
        # Spectra have variable numbers of peaks. Keep their order within each precursor.
        positions = pc.index_in(output["id"], value_set=table["id"])
        output = output.take(np.argsort(positions.to_numpy(), kind="stable"))
    return output.replace_schema_metadata(info)


def spectrum(ids, rows, annotation, mz, intensity, valid):
    """Remove only positions marked invalid by the adapter. Preserve true zeros."""
    if not valid.any(axis=1).all():
        raise ValueError(f"no fragments for input ids {ids.filter(~valid.any(axis=1)).to_pylist()}")
    values = intensity[valid]
    masses = mz[valid]
    if not (
        np.all(np.isfinite(values))
        and np.all(values >= 0)
        and np.all(np.isfinite(masses))
        and np.all(masses > 0)
    ):
        raise ValueError("invalid fragment m/z or intensity")
    i = np.nonzero(valid)[0]
    return pa.table(
        {
            "id": ids.take(i),
            "nce": np.asarray([r["nce"] for r in rows], dtype=np.float64)[i],
            "annotation": pa.array(annotation[valid], type=pa.string()),
            "mz": masses.astype(np.float64),
            "intensity": values.astype(np.float32),
        }
    )
