# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Shared validation, artifact verification and Arrow results."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .parallelism import apply_torch_threads, thread_counts, thread_scope
from .registry import MODELS, verify

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterator
    from pathlib import Path

    from numpy.typing import NDArray

AA = r"[ACDEFGHIKLMNPQRSTVWY]"
TOKEN = re.compile(rf"({AA})(?:\[UNIMOD:([1-9][0-9]*)\])?")
FORM = re.compile(rf"(?:\[UNIMOD:([1-9][0-9]*)\]-)?((?:{TOKEN.pattern})+)")
_MIN_RESIDUES = 2
_CAM = 4
OXIDATION = 35
STANDARD_MODS = {("C", _CAM), ("M", OXIDATION)}


@dataclass(frozen=True)
class Peptide:
    """Keep residue positions zero-based and N-terminal modifications separate."""

    sequence: str
    mods: dict[int, int]
    nterm: int

    @classmethod
    def parse(cls, text: object) -> Peptide:
        """Parse a supported ProForma sequence with localized UniMod identifiers."""
        if not isinstance(text, str) or not (match := FORM.fullmatch(text)):
            msg = f"unsupported peptidoform {text!r}, expected uppercase residues with [UNIMOD:id]"
            raise ValueError(msg)
        tokens = TOKEN.findall(match[2])
        return cls(
            "".join(aa for aa, _ in tokens),
            {i: int(m) for i, (_, m) in enumerate(tokens) if m},
            int(match[1] or 0),
        )

    def validate(
        self,
        *,
        max_length: int,
        mods: Collection[tuple[str, int]] = STANDARD_MODS,
        nterm: Collection[int] = (),
        require_cam: bool = True,
    ) -> None:
        """Check sequence length and allowed modifications for this model."""
        if not _MIN_RESIDUES <= len(self.sequence) <= max_length:
            msg = f"expected 2-{max_length} residues"
            raise ValueError(msg)
        if self.nterm and self.nterm not in nterm:
            msg = f"unsupported N-terminal UNIMOD:{self.nterm}"
            raise ValueError(msg)
        for i, aa in enumerate(self.sequence):
            mod = self.mods.get(i)
            if mod and (aa, mod) not in mods:
                msg = f"unsupported {aa}[UNIMOD:{mod}] at position {i + 1}"
                raise ValueError(msg)
            if require_cam and aa == "C" and mod != _CAM:
                msg = f"expected C[UNIMOD:4] at position {i + 1}"
                raise ValueError(msg)


def check_charge(value: object, maximum: int) -> None:
    """Require a positive integer charge within the model limit."""
    if type(value) is not int or not 1 <= value <= maximum:
        msg = f"charge must be an integer from 1 to {maximum}"
        raise ValueError(msg)


def check_nce(value: float, low: float = 0, high: float = 100) -> None:
    """Validate a finite normalized energy inside the model domain."""
    if type(value) not in (int, float) or not math.isfinite(value) or not low < value < high:
        msg = f"nce must be finite and strictly between {low} and {high}"
        raise ValueError(msg)


def _length_order(
    adapter: Any, peptides: list[Peptide], policy: str = "auto"
) -> NDArray[Any] | None:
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
    tasks: list[str] = MODELS[adapter.name]["tasks"]
    # A fitted spline uses the model's MS2 adapter at each energy.
    task = task or tasks[0]
    if task == "splines" and task not in tasks:
        task = "ms2"
    count = thread_counts({task: adapter.name}, None)[task]
    return execute(
        table, adapter, batch_size, prepared, verify(adapter.name, model_dir), threads=count
    )


def validate(table: object, adapter: Any, batch_size: int) -> Prepared:
    """Validate a single task before any of the configured models are opened."""
    if not isinstance(table, pa.Table):
        msg = "input must be a pyarrow.Table"
        raise TypeError(msg)
    if type(batch_size) is not int or batch_size < 1:
        msg = "batch_size must be a positive integer"
        raise ValueError(msg)
    if not len(table):
        msg = "empty input"
        raise ValueError(msg)
    columns = ("id", "peptidoform", *adapter.fields)
    for field in columns:
        if table.column_names.count(field) != 1:
            msg = f"expected one {field!r} column"
            raise ValueError(msg)
    ids = table["id"]
    if not (
        pa.types.is_string(ids.type)
        or pa.types.is_large_string(ids.type)
        or pa.types.is_integer(ids.type)
    ):
        msg = "expected string or integer id"
        raise ValueError(msg)
    rows = table.select(columns).to_pylist()
    return _validate_rows(rows, adapter)


def _validate_rows(rows: list[dict[str, Any]], adapter: Any) -> Prepared:
    seen: set[Any] = set()
    peptides: list[Peptide] = []
    errors: list[str] = []
    for index, row in enumerate(rows):
        key = row["id"]
        try:
            if key is None or (isinstance(key, str) and not key.strip()) or key in seen:
                msg = "empty or duplicate id"
                raise ValueError(msg)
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
    order: NDArray[np.intp] | None,
    threads: int,
) -> Iterator[pa.Table]:
    """Load a verified model once and yield complete precursor groups."""
    rows, peptides = prepared
    ids = table["id"]
    if order is not None:
        peptides = [peptides[int(i)] for i in order]
        rows = [rows[int(i)] for i in order]
        ids = ids.take(order)

    with thread_scope(threads), adapter.open(path) as infer:
        apply_torch_threads(threads)
        for i in range(0, len(rows), batch_size):
            batch = slice(i, i + batch_size)
            result = adapter.predict(infer, peptides[batch], rows[batch], ids.slice(i, batch_size))
            yield result


def execute(  # noqa: PLR0913 - keep existing CLI or adapter parameters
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
        output = output.take(np.argsort(np.asarray(positions), kind="stable"))
    return output.replace_schema_metadata(info)


@dataclass(frozen=True)
class IonLayout:
    """Energy-independent mapping of network columns to annotated fragments."""

    labels: NDArray[Any]
    mz: NDArray[Any]
    valid: NDArray[Any]
    columns: NDArray[Any] | None = None


def spectrum(
    ids: pa.Array[Any] | pa.ChunkedArray[Any],
    rows: list[dict[str, Any]],
    annotation: NDArray[Any],
    mz: NDArray[Any],
    intensity: NDArray[Any],
    valid: NDArray[Any],
) -> pa.Table:
    """Remove only positions marked invalid by the adapter. Preserve true zeros."""
    if not valid.any(axis=1).all():
        msg = f"no fragments for input ids {ids.filter(~valid.any(axis=1)).to_pylist()}"
        raise ValueError(msg)
    values = intensity[valid]
    masses = mz[valid]
    if not (
        np.all(np.isfinite(values))
        and np.all(values >= 0)
        and np.all(np.isfinite(masses))
        and np.all(masses > 0)
    ):
        msg = "invalid fragment m/z or intensity"
        raise ValueError(msg)
    i = np.nonzero(valid)[0]
    return pa.Table.from_pydict(
        {
            "id": ids.take(i),
            "nce": np.asarray([r["nce"] for r in rows], dtype=np.float64)[i],
            "annotation": pa.array(annotation[valid], type=pa.string()),
            "mz": masses.astype(np.float64),
            "intensity": values.astype(np.float32),
        }
    )
