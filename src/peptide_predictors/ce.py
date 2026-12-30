# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Shared fragment layout, single-energy inference and bounded spline fitting."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter, sleep
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import _adapter, artifacts, batching, core, encoding  # pyright: ignore[reportPrivateUsage]
from .artifacts import checksum
from .compact import LABEL, candidates
from .energy import fitter
from .parallelism import apply_torch_threads, thread_scope

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator

    from numpy.typing import NDArray

GROUP = 10_000
BUFFER = 256 * 1024**2
FIT_ROWS = 250_000
ENCODINGS = "encodings"


def ordered(frame: pl.DataFrame, adapter: Any, policy: str) -> pl.DataFrame:
    """Apply the same stable, global length order as the standalone runner."""
    threshold = 0 if policy == "always" else getattr(adapter, "sort_by_length_above", None)
    if policy == "never" or threshold is None:
        return frame
    length = pl.col("peptidoform").str.replace_all(r"\[UNIMOD:\d+\]|-", "").str.len_bytes()
    if frame.select(length.max()).item() <= threshold:
        return frame
    return frame.sort(length, maintain_order=True)


def batches(
    frame: pl.DataFrame,
    adapter: Any,
    size: int,
    path: Path,
    policy: str,
    threads: int,
    processes: int = 1,
) -> Iterator[pa.Table]:
    """Predict in the global order and divide the threads evenly over the processes."""
    inputs = ordered(frame, adapter, policy).select("id", "peptidoform", *adapter.fields)
    if processes == 1:
        return batching.serial(inputs, adapter, size, path, threads)
    return batching.parallel(inputs, adapter, size, path, threads // processes, processes)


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
    definitions = peaks.select("annotation", "mz")
    return batch.append_column("slots", slots), definitions.to_arrow()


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


def _ready(root: Path, index: int) -> bool:
    return (root / f"block-{index:06d}" / "ready.json").exists()


def _inputs(root: Path, index: int) -> tuple[pa.Table, dict[str, Any]]:
    folder = root / f"block-{index:06d}"
    block = json.loads((folder / "ready.json").read_text())
    if block["index"] != index or checksum(folder / "inputs.parquet") != block["inputs"]:
        msg = "corrupt CE input block"
        raise ValueError(msg)
    return pq.ParquetFile(folder / "inputs.parquet").read(use_threads=False), block


def _blocks(root: Path) -> Iterator[tuple[pa.Table, list[int]]]:
    keys: list[str] = []
    while True:
        final = root / "layout.json"
        # Snapshot finality first so a concurrent publish cannot hide the last block.
        finished = final.exists()
        if not _ready(root, len(keys)):
            if not finished:
                sleep(0.05)
                continue
            layout = json.loads(final.read_text())
            if keys == layout["keys"]:
                return
            msg = "missing or inconsistent published input block"
            raise ValueError(msg)
        table, block = _inputs(root, len(keys))
        keys.append(artifacts.key(block))
        yield table, block["counts"]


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


class _Predictor:
    """Evaluate the complete network for every batch."""

    def __init__(self, adapter: Any, infer: Any, size: int) -> None:
        self.adapter = adapter
        self.infer = infer
        self.size = size

    def _batches(self, table: pa.Table) -> list[pa.Table]:
        return [table.slice(i, self.size) for i in range(0, len(table), self.size)]

    def block(self, _index: int, table: pa.Table, nce: float) -> NDArray[np.float32]:
        return np.concatenate(
            [_sample(self.adapter, self.infer, batch, nce) for batch in self._batches(table)]
        )


class _SharedPredictor(_Predictor):
    """Reuse the encoded peptides of each batch for every energy."""

    def __init__(
        self, adapter: Any, network: Any, size: int, root: Path, shared: encoding.SharedEncodings
    ) -> None:
        super().__init__(adapter, network, size)
        self.root = root
        self.shared = shared

    def _encode(self, index: int) -> NDArray[Any]:
        table, _ = _inputs(self.root, index)
        parts: list[NDArray[Any]] = []
        # Encode the same batches as the complete network, so rounding stays the same.
        for batch in self._batches(table):
            rows = batch.drop(["slots"]).to_pylist()
            peptides = [core.Peptide.parse(r["peptidoform"]) for r in rows]
            parts.append(self.infer.encode(self.adapter.features(peptides, rows)))
        return np.concatenate(parts)

    def block(self, index: int, table: pa.Table, nce: float) -> NDArray[np.float32]:
        encoded = self.shared.get(index, self._encode, partial(_ready, self.root))
        parts: list[NDArray[np.float32]] = []
        for i, batch in enumerate(self._batches(table)):
            start = i * self.size
            decode = partial(self.infer.decode, encoded[start : start + self.size])
            parts.append(_sample(self.adapter, decode, batch, nce))
        self.shared.release(index)
        return np.concatenate(parts)


@contextmanager
def _predictor(
    root: Path, path: Path, meta: dict[str, Any], index: int, *, share: bool
) -> Generator[_Predictor]:
    adapter = _adapter("ms2", meta["models"]["ms2"])
    size = meta["batch_sizes"]["ms2"]
    if share:
        with encoding.split(adapter, path) as network:
            if network is not None:
                count = len(meta["ce_threads"])
                shared = encoding.SharedEncodings(root / ENCODINGS, index, count)
                yield _SharedPredictor(adapter, network, size, root, shared)
                return
    with adapter.open(path) as infer:
        yield _Predictor(adapter, infer, size)


def _write_blocks(
    root: Path,
    out: Path,
    meta: dict[str, Any],
    predictor: _Predictor,
    nce: float,
    *,
    report_dir: Path | None = None,
) -> int:
    index = meta["collision_energy"]["grid"].index(nce)
    progress = artifacts.Progress(
        report_dir or root, f"ce-{index:02d}", meta["ce_threads"][index], 0
    )
    progress.report(0, "waiting for layout")
    done = rows = 0
    schema = pa.schema(
        [("intensity", pa.float32())],
        metadata={"nce": str(nce)},
    )
    with pq.ParquetWriter(out, schema, compression="zstd", use_dictionary=False) as writer:
        for idx, (table, counts) in enumerate(_blocks(root)):
            count, expected = meta["ce_blocks"][idx] if "ce_blocks" in meta else counts
            if not idx:
                progress.total = json.loads((root / "block-000000/ready.json").read_text())["total"]
            intensity = predictor.block(idx, table, nce)
            if len(table) != count or len(intensity) != expected:
                msg = f"energy block {idx} differs from the shared layout"
                raise ValueError(msg)
            block = pa.Table.from_arrays([pa.array(intensity)], schema=schema)
            writer.add_key_value_metadata(
                {f"block-{idx}": hashlib.sha256(intensity.tobytes()).hexdigest()}
            )
            writer.write_table(block, row_group_size=expected)
            done += len(table)
            rows += expected
            progress.report(done)
        writer.add_key_value_metadata({"layout": checksum(root / "layout.json")})
    progress.report(done, "complete")
    return rows


def worker(
    root: Path, path: Path, index: int, *, replacement: tuple[Path, float] | None = None
) -> None:
    """Run one fixed NCE for the full ordered input, loading the network once."""
    started = perf_counter()
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_text())
    meta = data["meta"]
    nce = meta["collision_energy"]["grid"][index]
    threads = meta["ce_threads"][index]
    dest = root / f"ce-{index:02d}"
    if replacement:
        dest, nce = replacement
        meta["collision_energy"]["grid"][index] = nce
    artifacts.Progress(dest if replacement else root, f"ce-{index:02d}", threads, 0).report(
        0, "loading model"
    )
    # A replacement reads a finished layout, which may be mounted read-only.
    with (
        thread_scope(threads),
        _predictor(root, path, meta, index, share=replacement is None) as predictor,
    ):
        apply_torch_threads(threads)
        rows = _write_blocks(
            root,
            dest / "values.tmp",
            meta,
            predictor,
            nce,
            report_dir=dest if replacement else root,
        )
    (dest / "values.tmp").replace(dest / "intensities.parquet")
    record = {
        "index": index,
        "nce": nce,
        "manifest": checksum(manifest),
        "layout": checksum(root / "layout.json"),
        "sha256": checksum(dest / "intensities.parquet"),
        "rows": rows,
        "seconds": perf_counter() - started,
    }
    (dest / "complete.tmp").write_text(json.dumps(record))
    (dest / "complete.tmp").replace(dest / "complete.json")


def valid(root: Path, index: int, meta: dict[str, Any], directory: Path | None = None) -> bool:
    """Check every intensity block before trusting any part of a previous attempt."""
    dest = directory or root / f"ce-{index:02d}"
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
        return record["rows"] == sum(n for _, n in meta["ce_blocks"]) and record[
            "sha256"
        ] == checksum(dest / "intensities.parquet")
    except (FileNotFoundError, KeyError, TypeError, ValueError):
        return False


def _read_sample(
    stream: pq.ParquetFile, idx: int, definitions: pa.Table, nce: float, footer: dict[bytes, bytes]
) -> NDArray[np.float32]:
    block = stream.read_row_group(idx, use_threads=False)
    values = np.asarray(block["intensity"], dtype=np.float32)
    if (
        block.schema.names != ["intensity"]
        or block.schema.field("intensity").type != pa.float32()
        or len(block) != len(definitions)
        or float(stream.schema_arrow.metadata[b"nce"]) != nce
        or footer.get(f"block-{idx}".encode())
        != hashlib.sha256(values.tobytes()).hexdigest().encode()
    ):
        msg = f"fragment identities or NCE differ in energy block {idx}"
        raise ValueError(msg)
    return values


def merge(
    root: Path,
    meta: dict[str, Any],
    *,
    sources: list[Path] | None = None,
    output: Path | None = None,
) -> Iterator[pl.DataFrame]:
    """Read verified streams in grid order and fit complete spectra in bounded blocks."""
    started = perf_counter()
    fit = fitter(tuple(meta["collision_energy"]["grid"]))
    seconds = 0.0
    grid = meta["collision_energy"]["grid"]
    directories = sources or [root / f"ce-{i:02d}" for i in range(len(grid))]
    streams = [pq.ParquetFile(directory / "intensities.parquet") for directory in directories]
    if any(f.num_row_groups != len(meta["ce_blocks"]) for f in streams):
        msg = "incomplete CE intensity stream"
        raise ValueError(msg)
    layout = checksum(root / "layout.json").encode()
    footers = [f.metadata.metadata or {} for f in streams]
    if any(footer.get(b"layout") != layout for footer in footers):
        msg = "fragment identities differ from the shared layout"
        raise ValueError(msg)
    progress = artifacts.Progress(
        output or root,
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
        samples = [
            _read_sample(stream, idx, block, nce, footer)
            for stream, nce, footer in zip(streams, grid, footers, strict=True)
        ]
        inputs = pq.ParquetFile(root / f"block-{idx:06d}" / "inputs.parquet").read(
            columns=["id", "slots"], use_threads=False
        )
        slots = cast("pa.ListArray[Any]", inputs["slots"].combine_chunks())
        ids = np.repeat(
            np.asarray(inputs["id"], dtype=np.int64),
            np.asarray(slots.value_lengths(), dtype=np.int64),
        )
        block = block.append_column("id", pa.array(ids))
        start = 0
        while start < count:
            stop = min(start + FIT_ROWS, count)
            while stop < count and stop > start and ids[stop] == ids[stop - 1]:
                stop -= 1
            if stop == start:
                msg = "one spectrum exceeds spline block limit"
                raise ValueError(msg)
            matrix = np.column_stack([sample[start:stop] for sample in samples])
            t = perf_counter()
            coef = fit.fit(matrix)
            seconds += perf_counter() - t
            peaks = cast("pl.DataFrame", pl.from_arrow(block.slice(start, stop - start)))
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
