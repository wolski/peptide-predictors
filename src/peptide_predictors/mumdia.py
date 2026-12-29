"""Write native MuMDIA precursor and fragment Parquet tables."""

from collections.abc import Iterator
from contextlib import ExitStack
from itertools import chain
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .paired import PairedWriter


def _orders(sequence: str) -> Iterator[list[int]]:
    """Reverse before the last residue, then retry with MuMDIA's seeded shuffles."""
    last = len(sequence) - 1
    yield [*reversed(range(last)), last]
    mask = (1 << 64) - 1
    state = 0xCBF29CE484222325
    for byte in sequence.encode("ascii"):
        state = (state ^ byte) * 0x100000001B3 & mask
    state ^= 0xD1CE
    for _ in range(30):
        order = list(range(last + 1))
        for i in range(last - 1, 0, -1):
            state = (state + 0x9E3779B97F4A7C15) & mask
            z = (state ^ (state >> 30)) * 0xBF58476D1CE4E5B9 & mask
            z = (z ^ (z >> 27)) * 0x94D049BB133111EB & mask
            j = (z ^ (z >> 31)) % (i + 1)
            order[i], order[j] = order[j], order[i]
        yield order


def reverse_decoys(sequences: list[str]) -> dict[str, list[int]]:
    """Keep distinct base peptides disjoint even after collapsing isobaric I/L."""
    occupied = {s.replace("I", "L") for s in sequences}
    result: dict[str, list[int]] = {}
    for sequence in sequences:
        for order in _orders(sequence):
            key = "".join(sequence[i] for i in order).replace("I", "L")
            if key not in occupied:
                occupied.add(key)
                result[sequence] = order
                break
    return result


# Pin the native schema explicitly. The Rust reader needs 32-bit Utf8 offsets.
_TYPES = {
    "candidate_id": pa.uint32(),
    "base_peptide_id": pa.uint32(),
    "peptidoform_id": pa.uint32(),
    "peptidoform": pa.string(),
    "charge": pa.int32(),
    "precursor_mz": pa.float64(),
    "predicted_irt": pa.float32(),
    "predicted_im": pa.float64(),
    "label": pa.string(),
    "protein": pa.string(),
    "n_fragments": pa.int32(),
    "protein_ids": pa.string(),
    "protein_names": pa.string(),
    "genes": pa.string(),
    "mz": pa.float64(),
    "predicted_intensity": pa.float32(),
    "name": pa.string(),
    "ion_type": pa.string(),
    "ordinal": pa.int32(),
    "frag_charge": pa.int32(),
    "cardinality": pa.int32(),
}


_RANGE_WIDTH = 1 << 20
_MAX_RANGE_ROWS = 12 * _RANGE_WIDTH
_MAX_WRITERS = 32
_INPUT_ROWS = 524288
_OUTPUT_ROWS = 262144


def _write(chunks: Iterator[pl.DataFrame], path: Path, *, nullable: bool) -> None:
    first = next(chunks)
    schema = pa.schema([pa.field(name, _TYPES[name], nullable) for name in first.columns])
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for chunk in chain([first], chunks):
            writer.write_table(chunk.to_arrow().cast(schema))


def _bin() -> pl.Expr:
    # Match the native Float32 arithmetic, including half-to-even rounding.
    return (
        (pl.col("Product.Mz").cast(pl.Float32) * pl.lit(100, dtype=pl.Float32))
        .round(0)
        .clip(0, 999999)
        .cast(pl.Int32)
        .alias("bin")
    )


def _keys(ions: pl.DataFrame) -> pl.DataFrame:
    ids = ions["id"]
    if ids.null_count() or ids.n_unique() != len(ids):
        msg = "missing or duplicate source IDs"
        raise ValueError(msg)
    candidates = pl.int_range(ions.height, dtype=pl.UInt32, eager=True)
    if (
        ions.height % 2
        or not ions["candidate_id"].equals(candidates)
        or not ions["decoy"].equals(candidates % 2 == 1)
        or not ions["pair"].gather_every(2).equals(ions["pair"].gather_every(2, offset=1))
    ):
        msg = "expected contiguous target and decoy candidate IDs"
        raise ValueError(msg)
    return ions.select("id", "candidate_id", pl.col("sequence").str.len_chars().alias("length"))


def _partition(
    peaks: pl.LazyFrame, keys: pl.DataFrame, root: Path, width: int, expected: int
) -> list[list[Path]]:
    # _keys enforces m:1. Asking Polars to validate this join would materialize
    # the entire fragment table. Left order keeps the small lookup on the right.
    joined = peaks.join(keys.lazy(), on="id", maintain_order="left")
    paths: list[list[Path]] = [[] for _ in range(0, keys.height, width)]
    writers: dict[int, pq.ParquetWriter] = {}
    total = 0
    with ExitStack() as stack:
        for batch in joined.collect_batches(engine="streaming", chunk_size=_INPUT_ROWS):
            ordinal = batch["Fragment.Series.Number"]
            if ordinal.null_count() or (ordinal < 1).any() or (ordinal >= batch["length"]).any():
                msg = "fragment ordinal outside peptide"
                raise ValueError(msg)
            total += batch.height
            block = batch.drop("id", "length").with_columns(
                (pl.col("candidate_id") // width).alias("block")
            )
            for part in block.partition_by("block"):
                index = int(part["block"][0])
                table = part.drop("block").to_arrow()
                if index not in writers:
                    # Rotate to new pieces when the open-file budget is exhausted.
                    if len(writers) == _MAX_WRITERS:
                        stack.close()
                        writers.clear()
                    path = root / f"{index}-{len(paths[index])}.parquet"
                    paths[index].append(path)
                    writers[index] = stack.enter_context(
                        pq.ParquetWriter(path, table.schema, compression="zstd")
                    )
                writers[index].write_table(table)
    if total != expected:
        msg = "fragment count does not match retained precursors"
        raise ValueError(msg)
    return paths


def _cardinality(paths: list[list[Path]]) -> pl.DataFrame:
    """Count each target once per bin. A target belongs to exactly one range."""
    counts = pl.DataFrame(schema={"bin": pl.Int32, "cardinality": pl.Int32})
    for pieces in paths:
        local = (
            pl.read_parquet(pieces, columns=["candidate_id", "Product.Mz"], glob=False)
            .filter(pl.col("candidate_id") % 2 == 0)
            .select("candidate_id", _bin())
            .group_by("bin")
            .agg(pl.col("candidate_id").n_unique().cast(pl.Int32).alias("cardinality"))
        )
        counts = pl.concat([counts, local]).group_by("bin").sum()
    return counts


def _render(peaks: pl.DataFrame, counts: pl.DataFrame) -> pl.DataFrame:
    peaks = (
        peaks.with_columns(_bin())
        .join(counts, on="bin", how="left", maintain_order="left", validate="m:1")
        .with_columns(pl.col("cardinality").fill_null(0))
    )
    charge = pl.col("Fragment.Charge")
    return peaks.select(
        "candidate_id",
        pl.col("Product.Mz").cast(pl.Float64).alias("mz"),
        pl.col("Relative.Intensity").cast(pl.Float32).alias("predicted_intensity"),
        pl.concat_str(
            "Fragment.Type",
            "Fragment.Series.Number",
            pl.when(charge > 1).then(pl.concat_str(pl.lit("^"), charge)).otherwise(pl.lit("")),
        ).alias("name"),
        pl.col("Fragment.Type").alias("ion_type"),
        pl.col("Fragment.Series.Number").cast(pl.Int32).alias("ordinal"),
        charge.cast(pl.Int32).alias("frag_charge"),
        "cardinality",
    )


def _fragments(paths: list[list[Path]], width: int, sizes: pl.Series) -> Iterator[pl.DataFrame]:
    """Consume private range files and release their disk space as the output grows."""
    counts = _cardinality(paths)
    written = 0
    for index, pieces in enumerate(paths):
        frame = pl.read_parquet(pieces, glob=False)
        # The global pass is complete. No later range needs these files or their cache.
        for path in pieces:
            path.unlink()
        frame = frame.sort("candidate_id", "score", "source_order", descending=[False, True, False])
        runs = frame["candidate_id"].rle()
        start = index * width
        expected = sizes.slice(start, width)
        ids = pl.int_range(start, start + len(expected), dtype=pl.UInt32, eager=True)
        if not runs.struct.field("value").equals(ids) or not runs.struct.field("len").equals(
            expected
        ):
            msg = "fragment counts do not match candidate IDs"
            raise ValueError(msg)
        for part in frame.iter_slices(_OUTPUT_ROWS):
            yield _render(part, counts)
            written += part.height
            del part
        del frame
    if written != sizes.sum():
        msg = "unexpected total fragment count"
        raise ValueError(msg)


def _precursors(ions: pl.DataFrame) -> pl.DataFrame:
    # Even IDs are targets. Each following decoy shares the original peptide
    # and peptidoform IDs, precursor m/z, retention and mobility windows.
    targets = ions.filter(~pl.col("decoy")).select("pair", "sequence")
    bases = targets.select("sequence").unique(maintain_order=True).with_row_index("base_peptide_id")
    mapping = targets.join(bases, on="sequence", validate="m:1").select("pair", "base_peptide_id")
    ions = ions.join(mapping, on="pair", validate="m:1", maintain_order="left")
    key = (
        pl.when(pl.col("Protein.Names").str.contains(r"^[^;\s]+_[^;\s]+(;[^;\s]+_[^;\s]+)*$"))
        .then(pl.col("Protein.Names"))
        .otherwise(pl.col("Protein.Ids"))
    )
    mobility = (
        [pl.col("predicted_im").first().over("pair").cast(pl.Float64)]
        if "predicted_im" in ions
        else []
    )
    return ions.select(
        "candidate_id",
        (pl.col("candidate_id") // 2).cast(pl.UInt32).alias("peptidoform_id"),
        "base_peptide_id",
        pl.when("decoy")
        .then(pl.concat_str(pl.lit("DECOY_"), "peptidoform"))
        .otherwise(pl.col("peptidoform"))
        .alias("peptidoform"),
        pl.col("charge").cast(pl.Int32),
        pl.col("precursor_mz").cast(pl.Float64),
        pl.col("rt").first().over("pair").cast(pl.Float32).alias("predicted_irt"),
        pl.when("decoy").then(pl.lit("decoy")).otherwise(pl.lit("target")).alias("label"),
        pl.when("decoy").then(pl.concat_str(pl.lit("DECOY_"), key)).otherwise(key).alias("protein"),
        pl.col("n_fragments").cast(pl.Int32),
        *mobility,
        pl.col("Protein.Ids").alias("protein_ids"),
        pl.col("Protein.Names").alias("protein_names"),
        pl.col("Genes").alias("genes"),
    )


class MuMDIA(PairedWriter):
    """Write adjacent target and decoy records with shared search windows."""

    def validate(self, path: Path) -> None:
        """Check the output path and prerequisites before prediction."""
        if path.suffix in {".parquet", ".speclib", ".poin"}:
            msg = "MuMDIA requires a new output directory"
            raise ValueError(msg)

    def permutations(self, sequences: list[str], stage: Path) -> dict[str, list[int]]:  # noqa: ARG002 - shared adapter signature
        """Return zero-based residue permutations for eligible decoys."""
        return reverse_decoys(sequences)

    def export(
        self,
        dataset: Path,  # noqa: ARG002 - shared adapter signature
        ions: pl.DataFrame,
        peaks: pl.LazyFrame,
        target: Path,
        provenance: dict[str, Any],
    ) -> None:
        """Write adjacent pairs, then stream the globally ordered fragment ranges."""
        keys = _keys(ions)
        sizes = ions["n_fragments"]
        width = min(_RANGE_WIDTH, max(2, _MAX_RANGE_ROWS // cast("int", sizes.max()) // 2 * 2))
        with TemporaryDirectory(dir=target.parent, prefix="ranges-") as tmp:
            paths = _partition(peaks, keys, Path(tmp), width, int(sizes.sum()))
            del keys
            _write(
                _precursors(ions).iter_slices(_OUTPUT_ROWS),
                target / "lib_precursors.parquet",
                nullable=True,
            )
            _write(
                _fragments(paths, width, sizes), target / "lib_fragments.parquet", nullable=False
            )
        provenance["pairing"] = "reverse keeping C terminus, I/L collision checks, shared RT and IM"
