"""Write native MuMDIA precursor and fragment Parquet tables."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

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


def _write(frame: pl.LazyFrame, path: Path, *, nullable: bool) -> None:
    schema = pa.schema(
        [pa.field(name, _TYPES[name], nullable) for name in frame.collect_schema().names()]
    )
    with pq.ParquetWriter(path, schema, compression="zstd") as writer:
        for chunk in frame.collect_batches(chunk_size=262144):
            writer.write_table(chunk.to_arrow().cast(schema))


def _cardinality(peaks: pl.LazyFrame) -> pl.LazyFrame:
    """Distinct target precursors in each global 0.01 Da bin, including decoy lookups."""
    bins = (
        (pl.col("Product.Mz").cast(pl.Float32) * pl.lit(100, dtype=pl.Float32))
        .round(0)
        .clip(0, 999999)
        .cast(pl.Int32)
    )
    return peaks.with_columns(
        pl.col("candidate_id")
        .filter(pl.col("candidate_id") % 2 == 0)
        .n_unique()
        .over(bins)
        .cast(pl.Int32)
        .alias("cardinality")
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
        # Even IDs are targets. Each following decoy shares the original peptide
        # and peptidoform IDs, precursor m/z, retention and mobility windows.
        """Serialize the selected paired precursors and their sorted fragments."""
        targets = ions.filter(~pl.col("decoy")).select("pair", "sequence")
        bases = (
            targets.select("sequence").unique(maintain_order=True).with_row_index("base_peptide_id")
        )
        mapping = targets.join(bases, on="sequence", validate="m:1").select(
            "pair", "base_peptide_id"
        )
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
        precursors = ions.select(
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
            pl.when("decoy")
            .then(pl.concat_str(pl.lit("DECOY_"), key))
            .otherwise(key)
            .alias("protein"),
            pl.col("n_fragments").cast(pl.Int32),
            *mobility,
            pl.col("Protein.Ids").alias("protein_ids"),
            pl.col("Protein.Names").alias("protein_names"),
            pl.col("Genes").alias("genes"),
        )
        charge = pl.col("Fragment.Charge")
        fragments = _cardinality(peaks).select(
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
        _write(precursors.lazy(), target / "lib_precursors.parquet", nullable=True)
        _write(fragments, target / "lib_fragments.parquet", nullable=False)
        provenance["pairing"] = "reverse keeping C terminus, I/L collision checks, shared RT and IM"
