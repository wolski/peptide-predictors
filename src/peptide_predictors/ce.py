# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Shared fragment layout, single-energy inference and bounded spline fitting."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter, sleep
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import _adapter, artifacts, core  # pyright: ignore[reportPrivateUsage]
from .allocation import POINTS
from .energy import fitter
from .parallelism import apply_torch_threads, thread_scope
from .spectral import LABEL, candidates, checksum

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from typing import BinaryIO

    from numpy.typing import NDArray

GROUP = 10_000
BUFFER = 256 * 1024**2
FIT_ROWS = 250_000


def ordered(frame: pl.DataFrame, adapter: Any, policy: str) -> pl.DataFrame:
    """Apply the same stable, global length order as the standalone runner."""
    threshold = 0 if policy == "always" else getattr(adapter, "sort_by_length_above", None)
    if policy == "never" or threshold is None:
        return frame
    length = pl.col("peptidoform").str.replace_all(r"\[UNIMOD:\d+\]|-", "").str.len_bytes()
    if frame.select(length.max()).item() <= threshold:
        return frame
    return frame.sort(length, maintain_order=True)


def _layout(batch: pa.Table, model: Any, excluded: dict[str, int]) -> tuple[pa.Table, pa.Table]:
    """Make a common gather index before starting any of the energy workers."""
    rows, peptides = core.validate(batch, model, len(batch))
    layout: core.IonLayout = model.adapter.layout(peptides, rows)
    i, j = np.nonzero(layout.valid)
    cols = layout.columns[i, j] if layout.columns is not None else j
    all_peaks = pl.DataFrame(
        {
            "id": batch["id"].take(i),
            "annotation": pa.array(layout.labels[i, j], type=pa.string()),
            "mz": layout.mz[i, j].astype(np.float64),
            "slot": cols.astype(np.int32),
            "row": i,
        }
    )
    peaks = all_peaks.filter(pl.col("annotation").str.contains(LABEL))
    excluded["unsupported_ions"] = excluded.get("unsupported_ions", 0) + len(all_peaks) - len(peaks)
    if peaks.select("id", "annotation").is_duplicated().any():
        msg = "duplicate fragment identity"
        raise ValueError(msg)
    if not peaks.select((pl.col("mz").is_finite() & (pl.col("mz") > 0)).all()).item():
        msg = "invalid fragment mass"
        raise ValueError(msg)
    counts = np.bincount(peaks["row"].to_numpy(), minlength=len(batch))
    if not counts.all():
        msg = "no library-supported fragments for a spectrum"
        raise ValueError(msg)
    offsets = np.r_[0, counts.cumsum()]
    slots = pa.ListArray.from_arrays(
        pa.array(offsets, type=pa.int32()), pa.array(peaks["slot"].to_numpy(), type=pa.int32())
    )
    return batch.append_column("slots", slots), peaks.select("id", "annotation", "mz").to_arrow()


def _groups(
    frame: pl.DataFrame, model: Any, meta: dict[str, Any]
) -> Iterator[tuple[pa.Table, pa.Table]]:
    size = meta["batch_sizes"]["ms2"]
    inputs: list[pa.Table] = []
    layouts: list[pa.Table] = []
    used = rows = 0
    for batch in frame.iter_slices(size):
        table, peaks = _layout(batch.to_arrow(), model, meta["excluded"])
        needed = table.nbytes + peaks.nbytes
        if inputs and (rows + len(batch) > GROUP or used + needed > BUFFER):
            yield pa.concat_tables(inputs), pa.concat_tables(layouts)
            inputs.clear()
            layouts.clear()
            used = rows = 0
        inputs.append(table)
        layouts.append(peaks)
        used += needed
        rows += len(batch)
    yield pa.concat_tables(inputs), pa.concat_tables(layouts)


def prepare(
    root: Path,
    frame: pl.DataFrame,
    model: Any,
    meta: dict[str, Any],
    *,
    dispatch: Callable[[], None] | None = None,
) -> None:
    """Publish closed, numbered layout blocks while the prediction workers run."""
    if not len(frame) or frame["id"].n_unique() != len(frame):
        msg = "expected nonempty unique spectrum IDs"
        raise ValueError(msg)
    blocks: list[list[int]] = []
    descriptors: list[str] = []
    progress = artifacts.Progress(
        root, "layout", meta.get("schedule", {}).get("layout", 1), len(frame)
    )
    done = 0
    total_peaks = 0
    for idx, (inputs, peaks) in enumerate(_groups(frame, model, meta)):
        folder = root / f"block-{idx:06d}"
        folder.mkdir()
        request = folder / "inputs.parquet"
        fragments = folder / "fragments.parquet"
        pq.write_table(inputs, request, compression="zstd")
        pq.write_table(peaks, fragments, compression="zstd")
        done += len(inputs)
        total_peaks += len(peaks)
        required = total_peaks * 80 * len(frame) // done
        if shutil.disk_usage(root).free < required:
            msg = f"need approximately {required} free bytes for streams and fitted library"
            raise OSError(msg)
        blocks.append([len(inputs), len(peaks)])
        block = {
            "index": idx,
            "counts": blocks[-1],
            "inputs": checksum(request),
            "peaks": checksum(fragments),
            "total": len(frame),
        }
        descriptors.append(artifacts.key(block))
        artifacts.write(folder / "ready.json", block)
        progress.report(done)
        if dispatch is not None:
            dispatch()
    meta["ce_blocks"] = blocks
    artifacts.write(
        root / "layout.json",
        {
            "blocks": blocks,
            "keys": descriptors,
            "excluded": meta["excluded"],
            "spectra": len(frame),
        },
    )
    progress.report(done, "complete")


def check_layout(root: Path) -> dict[str, Any]:
    """Verify all indexed blocks before restoring or fitting an MS2 layout."""
    layout = json.loads((root / "layout.json").read_text())
    for idx, (counts, key) in enumerate(zip(layout["blocks"], layout["keys"], strict=True)):
        folder = root / f"block-{idx:06d}"
        block = json.loads((folder / "ready.json").read_text())
        if (
            block["index"] != idx
            or block["counts"] != counts
            or artifacts.key(block) != key
            or block["inputs"] != checksum(folder / "inputs.parquet")
            or block["peaks"] != checksum(folder / "fragments.parquet")
        ):
            msg = f"block {idx} does not match the sealed layout"
            raise ValueError(msg)
    if sum(n for n, _ in layout["blocks"]) != layout["spectra"]:
        msg = "incomplete spectrum layout"
        raise ValueError(msg)
    return layout


def _blocks(root: Path) -> Iterator[tuple[pa.Table, list[int]]]:
    keys: list[str] = []
    while True:
        folder = root / f"block-{len(keys):06d}"
        ready = folder / "ready.json"
        final = root / "layout.json"
        # Snapshot finality first so a concurrent publish cannot hide the last block.
        finished = final.exists()
        if not ready.exists():
            if not finished:
                sleep(0.05)
                continue
            layout = json.loads(final.read_text())
            if keys == layout["keys"]:
                return
            msg = "missing or inconsistent published input block"
            raise ValueError(msg)
        block = json.loads(ready.read_text())
        if block["index"] != len(keys) or checksum(folder / "inputs.parquet") != block["inputs"]:
            msg = "corrupt CE input block"
            raise ValueError(msg)
        keys.append(artifacts.key(block))
        yield pq.ParquetFile(folder / "inputs.parquet").read(use_threads=False), block["counts"]


def _sample(adapter: Any, infer: Any, batch: pa.Table, nce: float) -> NDArray[np.float32]:
    slots = cast("pa.ListArray[Any]", batch["slots"].combine_chunks())
    rows = batch.drop(["slots"]).to_pylist()
    for row in rows:
        row["nce"] = nce
    peptides = [core.Peptide.parse(r["peptidoform"]) for r in rows]
    y = adapter.intensities(infer, peptides, rows)
    if len(y) != len(rows):
        msg = "unexpected number of predicted spectra"
        raise ValueError(msg)
    index = np.repeat(np.arange(len(rows)), np.diff(np.asarray(slots.offsets, dtype=np.int64)))
    out = np.asarray(y[index, slots.flatten().to_numpy()], dtype="<f4")
    if not np.isfinite(out).all() or (out < 0).any():
        msg = "invalid CE intensities"
        raise ValueError(msg)
    return out


def _write_blocks(
    root: Path, out: BinaryIO, meta: dict[str, Any], adapter: Any, infer: Any, nce: float
) -> list[str]:
    hashes: list[str] = []
    index = meta["collision_energy"]["grid"].index(nce)
    progress = artifacts.Progress(root, f"ce-{index:02d}", meta["ce_threads"][index], 0)
    progress.report(0, "waiting for layout")
    done = 0
    for idx, (table, counts) in enumerate(_blocks(root)):
        count, expected = meta.get("ce_blocks", [])[idx] if "ce_blocks" in meta else counts
        if not idx:
            progress.total = json.loads((root / "block-000000/ready.json").read_text())["total"]
        start = out.tell()
        h = hashlib.sha256()
        for offset in range(0, len(table), meta["batch_sizes"]["ms2"]):
            chunk = table.slice(offset, meta["batch_sizes"]["ms2"])
            values = _sample(adapter, infer, chunk, nce)
            out.write(values)
            h.update(values)
        if len(table) != count or out.tell() - start != expected * 4:
            msg = f"energy block {idx} differs from the shared layout"
            raise ValueError(msg)
        hashes.append(h.hexdigest())
        done += len(table)
        progress.report(done)
    progress.report(done, "complete")
    return hashes


def worker(root: Path, path: Path, index: int) -> None:
    """Run one fixed NCE for the full ordered input, loading the network once."""
    started = perf_counter()
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text())
    meta = data["meta"]
    nce = meta["collision_energy"]["grid"][index]
    threads = meta["ce_threads"][index]
    dest = root / f"ce-{index:02d}"
    artifacts.Progress(root, dest.name, threads, 0).report(0, "loading model")
    adapter = _adapter("ms2", meta["models"]["ms2"])
    with (
        thread_scope(threads),
        adapter.open(path) as infer,
        (dest / "values.tmp").open("wb") as out,
    ):
        apply_torch_threads(threads)
        hashes = _write_blocks(root, out, meta, adapter, infer, nce)
    (dest / "values.tmp").replace(dest / "values.f32")
    record = {
        "index": index,
        "nce": nce,
        "manifest": checksum(manifest),
        "layout": checksum(root / "layout.json"),
        "hashes": hashes,
        "seconds": perf_counter() - started,
    }
    (dest / "complete.tmp").write_text(json.dumps(record))
    (dest / "complete.tmp").replace(dest / "complete.json")


def valid(root: Path, index: int, meta: dict[str, Any]) -> bool:
    """Check every intensity block before trusting any part of a previous attempt."""
    dest = root / f"ce-{index:02d}"
    try:
        record = json.loads((dest / "complete.json").read_text())
        if (
            not 0 <= record["seconds"] < float("inf")
            or record["index"] != index
            or record["nce"] != meta["collision_energy"]["grid"][index]
            or record["manifest"] != checksum(root / "manifest.json")
            or record["layout"] != checksum(root / "layout.json")
        ):
            return False
        with (dest / "values.f32").open("rb") as stream:
            for (_, size), digest in zip(meta["ce_blocks"], record["hashes"], strict=True):
                block = stream.read(size * 4)
                if len(block) != size * 4 or hashlib.sha256(block).hexdigest() != digest:
                    return False
            return not stream.read(1)
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def merge(root: Path, meta: dict[str, Any]) -> Iterator[pl.DataFrame]:
    """Read four verified streams in grid order and fit complete spectra in bounded blocks."""
    started = perf_counter()
    fit = fitter(tuple(meta["collision_energy"]["grid"]))
    seconds = 0.0
    with ExitStack() as stack:
        streams = [
            stack.enter_context((root / f"ce-{i:02d}" / "values.f32").open("rb"))
            for i in range(POINTS)
        ]
        progress = artifacts.Progress(
            root,
            "fit",
            meta.get("schedule", {}).get("layout", 1),
            sum(n for _, n in meta["ce_blocks"]),
        )
        done = 0
        for idx, (_, count) in enumerate(meta["ce_blocks"]):
            block = pq.ParquetFile(root / f"block-{idx:06d}" / "fragments.parquet").read(
                use_threads=False
            )
            if len(block) != count:
                msg = f"invalid fragment count for block {idx}"
                raise ValueError(msg)
            ids = np.asarray(block["id"], dtype=np.int64)
            start = 0
            while start < count:
                stop = min(start + FIT_ROWS, count)
                while stop < count and stop > start and ids[stop] == ids[stop - 1]:
                    stop -= 1
                if stop == start:
                    msg = "one spectrum exceeds spline block limit"
                    raise ValueError(msg)
                size = stop - start
                matrix = np.column_stack([np.fromfile(f, dtype="<f4", count=size) for f in streams])
                if len(matrix) != size:
                    msg = "truncated CE intensity stream"
                    raise ValueError(msg)
                t = perf_counter()
                coef = fit.fit(matrix)
                seconds += perf_counter() - t
                peaks = cast("pl.DataFrame", pl.from_arrow(block.slice(start, size)))
                yield candidates(peaks.with_columns(pl.Series("coefficients", coef)))
                start = stop
            done += count
            progress.report(done)
    progress.report(done, "complete")
    del meta["ce_blocks"]
    meta["timings"]["fit_seconds"] = seconds
    meta["timings"]["merge_and_save_seconds"] = perf_counter() - started


if __name__ == "__main__":
    worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
