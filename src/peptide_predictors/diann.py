"""Write predicted targets using the DIA-NN 2.7 fragment-level Parquet schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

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
SCHEMA = pa.schema([pa.field(name, dtype, nullable=False) for name, dtype in _FIELDS.items()])


def _proteins(dataset: Path) -> pl.LazyFrame:
    """Resolve the eligible occurrences of each form, including terminal modifications."""

    def scan(name: str) -> pl.LazyFrame:
        return pl.scan_parquet(dataset / f"{name}.parquet", glob=False)

    token = pl.col("header").str.strip_prefix(">").str.extract(r"^(\S+)", 1)
    uniprot = r"^(?:sp|tr)\|([^|]+)\|([^|]+)$"
    proteins = scan("proteins").select(
        "protein_row",
        token.str.extract(uniprot, 1).fill_null(token).alias("accession"),
        token.str.extract(uniprot, 2).fill_null(token).alias("entry"),
        pl.col("header").str.extract(r"(?:^|\s)GN=(\S+)", 1).alias("gene"),
    )
    return (
        scan("origins")
        .join(scan("occurrences"), on="occurrence_id", validate="m:1")
        .join(proteins, on="protein_row", validate="m:1")
        .sort("occurrence_id")
        .group_by("form_id")
        .agg(
            pl.col("accession").unique(maintain_order=True).str.join(";").alias("Protein.Ids"),
            pl.col("entry").unique(maintain_order=True).str.join(";").alias("Protein.Names"),
            pl.col("gene").drop_nulls().unique(maintain_order=True).str.join(";").alias("Genes"),
            (pl.col("accession").n_unique() == 1).cast(pl.Int64).alias("Proteotypic"),
            pl.col("protein_n_term").any().cast(pl.Int64).alias("N.Term"),
            pl.col("protein_c_term").any().cast(pl.Int64).alias("C.Term"),
        )
    )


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
        .join(_proteins(dataset), on="form_id", how="left", validate="m:1")
        .with_columns(
            pl.concat_str("Modified.Sequence", "Precursor.Charge").alias("Precursor.Id"),
            pl.col("Protein.Ids").alias("Protein.Group"),
        )
    )


def _fragments(results: Path) -> pl.LazyFrame:
    # Parse complete labels only. Never relabel an isotope, loss or internal ion as intact.
    labels = r"^([by])([1-9][0-9]*)(?:[-](H2O|NH3))?(?:[+^]([1-9][0-9]*))?$"
    label = pl.col("annotation")
    value = pl.col("intensity")
    return pl.scan_parquet(results / "ms2.parquet", glob=False).select(
        "id",
        pl.col("mz").alias("Product.Mz"),
        (value / value.max().over("id")).alias("Relative.Intensity"),
        label.str.extract(labels, 1).alias("Fragment.Type"),
        label.str.extract(labels, 2).cast(pl.Int64).alias("Fragment.Series.Number"),
        label.str.extract(labels, 3).fill_null("noloss").alias("Fragment.Loss.Type"),
        label.str.extract(labels, 4).fill_null("1").cast(pl.Int64).alias("Fragment.Charge"),
    )


def write_library(
    dataset: Path, projected: Path, results: Path, target: Path, provenance: dict[str, Any]
) -> int:
    """Write a staged, target-only library. The caller publishes it after validation."""
    data = (
        _fragments(results)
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
    schema = SCHEMA.with_metadata({b"peptide-predictors": json.dumps(provenance).encode()})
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
