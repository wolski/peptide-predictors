"""Pack complete spectra once, in target mass order, independently of inference order."""

# Arrow stubs have partial generic signatures.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import ipc

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

# Partition by spectrum count, sort the small spectrum index, then gather whole lists.
RANGE = 131072
BLOCK = 4096
LABEL = r"^([by])([1-9][0-9]*)(?:[-](H2O|NH3))?(?:[+^]([1-9][0-9]*))?$"


def candidates(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the union of writer-supported b/y annotations, including zero intensities."""
    label = pl.col("annotation")
    signal = "coefficients" if "coefficients" in frame else "intensity"
    return (
        frame.select(
            pl.col("id").cast(pl.Int64).alias("spectrum_id"),
            "annotation",
            pl.col("mz").cast(pl.Float64),
            label.str.extract(LABEL, 1).alias("series"),
            label.str.extract(LABEL, 2).cast(pl.Int32).alias("ordinal"),
            label.str.extract(LABEL, 3).fill_null("noloss").alias("loss"),
            label.str.extract(LABEL, 4).fill_null("1").cast(pl.Int32).alias("fragment_charge"),
            pl.col(signal).cast(
                pl.Array(pl.Float32, 4) if signal == "coefficients" else pl.Float32
            ),
        )
        .drop_nulls("series")
        .with_columns(
            (pl.col("spectrum_id").cum_count().over("spectrum_id") - 1).alias("source_order")
        )
    )


def files(meta: dict[str, Any]) -> tuple[str, ...]:
    """Return the immutable MS2 product names for this energy representation."""
    fixed = meta["collision_energy"]["kind"] == "fixed"
    return (
        "spectra.parquet",
        "fragments.parquet",
        "annotations.parquet",
        "intensity.parquet" if fixed else "coefficients.parquet",
    )


def _ranks(ions: pl.DataFrame) -> pl.DataFrame:
    # A shared decoy can have different parents in the two engines. Give the
    # MuMDIA membership priority. Other writers follow their own logical order.
    return (
        ions.select("spectrum_id", "pair", "precursor_mz", "role")
        .sort(pl.col("role") == "pioneer", "precursor_mz", "pair", pl.col("role") != "target")
        .unique("spectrum_id", maintain_order=True, keep="first")
        .select("spectrum_id")
        .with_row_index("rank")
        .sort("spectrum_id")
    )


def _lists(
    frame: pl.DataFrame, labels: dict[str, int], ranks: pl.DataFrame, start: int
) -> pa.Table:
    runs = frame["spectrum_id"].rle().struct.unnest()
    ids = runs["value"]
    counts = runs["len"].to_numpy()
    offsets = np.r_[np.int64(0), counts.cumsum(dtype=np.int64)]
    at = ranks["spectrum_id"].search_sorted(ids)
    if (at >= len(ranks)).any() or not ranks["spectrum_id"].gather(at).equals(ids):
        msg = "unknown spectrum in fragment layout"
        raise ValueError(msg)
    ranks_in_batch = ranks["rank"].gather(at)
    if not np.array_equal(
        frame["source_order"].to_numpy(), np.arange(len(frame)) - np.repeat(offsets[:-1], counts)
    ):
        msg = "fragment source order is not contiguous"
        raise ValueError(msg)
    label = cast(
        "pa.DictionaryArray[Any, Any]", frame["annotation"].rechunk().to_arrow().dictionary_encode()
    )
    codes = pa.array(
        [
            labels.setdefault(name, len(labels))
            for name in cast("list[str]", label.dictionary.to_pylist())
        ],
        type=pa.uint32(),
    )
    signal = "coefficients" if "coefficients" in frame else "intensity"
    arrays: list[Any] = [
        frame["mz"].rechunk().to_arrow(),
        codes.take(label.indices),
        frame[signal].rechunk().to_arrow(),
    ]
    peaks = pa.StructArray.from_arrays(arrays, names=["mz", "label", signal])
    columns: list[Any] = [
        ranks_in_batch.to_arrow(),
        ids.to_arrow(),
        pa.array(np.arange(start, start + len(ids), dtype=np.uint64)),
        pa.ListArray.from_arrays(offsets, peaks),
    ]
    return pa.Table.from_arrays(
        columns,
        names=["rank", "spectrum_id", "original", "peaks"],
    )


def _partition(
    folder: Path, ranks: pl.DataFrame, frames: Iterable[pl.DataFrame], labels: dict[str, int]
) -> list[Path]:
    writers: dict[int, Any] = {}
    start = 0
    with ExitStack() as stack:
        for frame in frames:
            table = _lists(frame, labels, ranks, start)
            start += len(table)
            parts = np.asarray(table["rank"], dtype=np.uint32) // RANGE
            order = np.argsort(parts, kind="stable")
            cuts = np.flatnonzero(np.diff(parts[order])) + 1
            for indices in np.split(order, cuts):
                part = int(parts[indices[0]])
                if part not in writers:
                    writers[part] = stack.enter_context(
                        ipc.new_stream(str(folder / str(part)), table.schema)
                    )
                writers[part].write_table(table.take(indices))
    if not start:
        msg = "no candidate fragments"
        raise ValueError(msg)
    return [folder / str(i) for i in sorted(writers)]


def _ordered(paths: list[Path], expected: int) -> Iterator[pa.Table]:
    pos = 0
    for path in paths:
        with pa.memory_map(str(path), "r") as stream, ipc.open_stream(stream) as reader:
            data = reader.read_all().combine_chunks()
        path.unlink()
        positions = np.asarray(data["rank"], dtype=np.uint32)
        order = np.argsort(positions)
        if not np.array_equal(positions[order], np.arange(pos, pos + len(data))):
            msg = "invalid or repeated spectrum rank"
            raise ValueError(msg)
        pos += len(data)
        for i in range(0, len(data), BLOCK):
            yield data.take(order[i : i + BLOCK])
        del data
    if pos != expected:
        msg = "missing spectra in packed index"
        raise ValueError(msg)


def pack(
    root: Path, ions: pl.DataFrame, frames: Iterable[pl.DataFrame], meta: dict[str, Any]
) -> int:
    """Reorder once on disk. Keep the three row-group boundaries synchronized."""
    if ions.is_empty():
        msg = "no candidate fragments"
        raise ValueError(msg)
    ranks = _ranks(ions)
    labels: dict[str, int] = {}
    names = files(meta)
    count = 0
    with TemporaryDirectory(dir=root, prefix="pack-") as work, ExitStack() as stack:
        paths = _partition(Path(work), ranks, frames, labels)
        writers: dict[str, Any] = {}
        for index, table in enumerate(_ordered(paths, len(ranks))):
            lists = cast("pa.ListArray[Any]", table["peaks"].combine_chunks())
            peaks = pa.Table.from_struct_array(cast("pa.StructArray", lists.flatten()))
            offsets = lists.offsets.slice(0, len(table))
            spectra = (
                table.drop(["peaks", "rank"])
                .append_column("block", pa.array(np.full(len(table), index, dtype=np.uint32)))
                .append_column("offset", offsets)
                .append_column("count", lists.value_lengths())
            )
            for name, batch in (
                (names[0], spectra),
                (names[1], peaks.select(["mz", "label"])),
                (names[3], peaks.drop(["mz", "label"])),
            ):
                if name not in writers:
                    writers[name] = stack.enter_context(
                        pq.ParquetWriter(
                            root / name, batch.schema, compression="zstd", use_dictionary=["label"]
                        )
                    )
                writers[name].write_table(batch, row_group_size=len(batch))
            count += len(peaks)
        pl.DataFrame({"annotation": list(labels)}).write_parquet(root / names[2])
    return count


def label_table(root: Path) -> pl.DataFrame:
    """Decode the lossless annotation dictionary once per export."""
    labels = pl.read_parquet(root / "annotations.parquet", glob=False).with_columns(
        pl.lit(0).alias("id"), pl.lit(1.0).alias("mz"), pl.lit(0.0).alias("intensity")
    )
    fields = candidates(labels).select("annotation", "series", "ordinal", "loss", "fragment_charge")
    if len(fields) != len(labels):
        msg = "invalid compact annotation dictionary"
        raise ValueError(msg)
    return fields


def blocks(root: Path, meta: dict[str, Any]) -> Iterator[tuple[pl.DataFrame, pl.DataFrame]]:
    """Read each aligned spectrum index, layout and prediction block together."""
    a, b, _, d = files(meta)
    readers = [pq.ParquetFile(root / name) for name in (a, b, d)]
    if len({r.num_row_groups for r in readers}) != 1:
        msg = "inconsistent compact spectrum layout"
        raise ValueError(msg)
    for i in range(readers[0].num_row_groups):
        index, layout, values = [
            cast("pl.DataFrame", pl.from_arrow(r.read_row_group(i, use_threads=False)))
            for r in readers
        ]
        counts = index["count"].to_numpy()
        starts = index["offset"].to_numpy()
        if (
            (index["block"] != i).any()
            or (counts <= 0).any()
            or len(layout) != len(values)
            or counts.sum() != len(layout)
            or not np.array_equal(starts, counts.cumsum() - counts)
        ):
            msg = "inconsistent spectrum offsets or signal lengths"
            raise ValueError(msg)
        yield index, layout.hstack(values)


def scan(root: Path, meta: dict[str, Any]) -> Iterator[pl.DataFrame]:
    """Provide the same complete spectrum interface as the version 1 reader."""
    fields = label_table(root)
    for index, layout in blocks(root, meta):
        counts = index["count"].to_numpy()
        starts = index["offset"].to_numpy()
        ids = np.repeat(index["spectrum_id"].to_numpy(), counts)
        source = np.arange(len(layout), dtype=np.uint32) - np.repeat(
            starts.astype(np.uint32), counts
        )
        yield pl.concat(
            [
                pl.DataFrame({"spectrum_id": ids, "source_order": source}),
                layout.drop("label"),
                fields[layout["label"]],
            ],
            how="horizontal",
        )
