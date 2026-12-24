"""Write predicted targets using the DIA-NN 2.7 fragment-level Parquet schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .config import PredictionConfig
from .library_fields import fragments, proteins

_S, _I, _F = pa.string(), pa.int64(), pa.float32()
_FIELDS = {
    "Precursor.Id": _S,
    "Modified.Sequence": _S,
    "Stripped.Sequence": _S,
    "Precursor.Charge": _I,
    "Proteotypic": _I,
    "Decoy": _I,
    "N.Term": _I,
    "C.Term": _I,
    "RT": _F,
    "IM": _F,
    "Q.Value": _F,
    "Peptidoform.Q.Value": _F,
    "PTM.Site.Confidence": _F,
    "PG.Q.Value": _F,
    "Precursor.Mz": _F,
    "Product.Mz": _F,
    "Relative.Intensity": _F,
    "Fragment.Type": _S,
    "Fragment.Charge": _I,
    "Fragment.Series.Number": _I,
    "Fragment.Loss.Type": _S,
    "Fragment.Score": _F,
    "Exclude.From.Quant": _I,
    "Protein.Ids": _S,
    "Protein.Group": _S,
    "Protein.Names": _S,
    "Genes": _S,
    "Flags": _I,
    "Source.Id": _S,
}
_COLUMNS = [pa.field(name, dtype, nullable=False) for name, dtype in _FIELDS.items()]
SCHEMA = pa.schema(_COLUMNS)


def _ions(dataset: Path, projected: Path, results: Path) -> pl.LazyFrame:
    ions = pl.scan_parquet(projected, glob=False).select(
        "id",
        "form_id",
        "Modified.Sequence",
        "Stripped.Sequence",
        "Precursor.Charge",
        "Precursor.Mz",
    )
    # RT and IM have already been restricted to the IDs passing fragment selection.
    kept = pl.scan_parquet(results / "rt.parquet", glob=False).select(
        "id", pl.col("rt").alias("RT")
    )
    if (results / "im.parquet").exists():
        im = pl.scan_parquet(results / "im.parquet", glob=False).select(
            "id", pl.col("predicted_im").alias("IM")
        )
        kept = kept.join(im, on="id", how="left", validate="1:1")
    else:
        kept = kept.with_columns(pl.lit(0.0).alias("IM"))
    return (
        kept.join(ions, on="id", how="left", validate="1:1")
        .join(proteins(dataset), on="form_id", how="left", validate="m:1")
        .with_columns(
            pl.concat_str("Modified.Sequence", "Precursor.Charge").alias("Precursor.Id"),
            pl.col("Protein.Ids").alias("Protein.Group"),
        )
    )


def write_library(
    dataset: Path, projected: Path, results: Path, target: Path, provenance: dict[str, Any]
) -> int:
    """Write a staged, target-only library. The caller publishes it after validation."""
    data = (
        fragments(results)
        .join(
            _ions(dataset, projected, results),
            on="id",
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .with_columns(
            pl.lit(0).alias("Decoy"),
            pl.lit(0.0).alias("Q.Value"),
            pl.lit(0.0).alias("Peptidoform.Q.Value"),
            pl.lit(1.0).alias("PTM.Site.Confidence"),
            pl.lit(0.0).alias("PG.Q.Value"),
            pl.lit(0.0).alias("Fragment.Score"),
            pl.lit(0).alias("Exclude.From.Quant"),
            # First retained fragment gets bits 0 and 4, every other row bit 0.
            (1 + 16 * pl.col("id").is_first_distinct().cast(pl.Int64)).alias("Flags"),
            pl.lit("").alias("Source.Id"),
        )
        .select(SCHEMA.names)
    )
    schema = pa.schema(_COLUMNS, metadata={b"peptide-predictors": json.dumps(provenance).encode()})
    rows = 0
    with pq.ParquetWriter(target, schema, compression="zstd") as writer:
        for batch in data.collect_batches(chunk_size=131072):
            if batch["Fragment.Type"].null_count():
                raise ValueError(
                    "DIA-NN export requires b/y ions with supported charges and losses"
                )
            if any(batch.null_count().row(0)):
                raise ValueError("missing precursor, protein or prediction in library join")
            if not batch.select(
                pl.all_horizontal(
                    pl.col("Relative.Intensity").is_finite(),
                    pl.col("Relative.Intensity").is_between(0, 1),
                    pl.col("RT").is_finite(),
                    pl.col("IM").is_finite(),
                    pl.col("IM") >= 0,
                    pl.col("Product.Mz").is_finite(),
                    pl.col("Product.Mz") > 0,
                    pl.col("Fragment.Series.Number") < pl.col("Stripped.Sequence").str.len_chars(),
                ).all()
            ).item():
                raise ValueError("invalid signal, RT, mobility or fragment in library")
            writer.write_table(batch.to_arrow().cast(schema))
            rows += batch.height
    if not rows:
        raise ValueError("empty spectral library")
    return rows


class Diann:
    retain_splines = False

    def configure(self, cfg: PredictionConfig) -> None:
        if set(cfg.fragments.ion_types or []) - {"b", "y"}:
            raise ValueError("DIA-NN export supports only b/y ions")
        cfg.fragments.ion_types = cfg.fragments.ion_types or ["b", "y"]

    def validate(self, path: Path) -> None:
        if path.suffix != ".parquet":
            raise ValueError("--out-lib must name a new .parquet file")

    def prepare(self, dataset: Path, stage: Path, stats: dict[str, Any]) -> Path:
        return dataset / "precursors.parquet"

    def write(
        self,
        dataset: Path,
        projected: Path,
        results: Path,
        target: Path,
        provenance: dict[str, Any],
    ) -> None:
        rows = write_library(dataset, projected, results, target, provenance)
        if rows != provenance["fragments"]:
            raise ValueError("fragment count changed during library export")
