"""Shared origin and fragment fields for predicted library writers."""

from pathlib import Path

import polars as pl


def origins(dataset: Path) -> pl.LazyFrame:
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
    )


def proteins(dataset: Path) -> pl.LazyFrame:
    """Group each peptidoform's eligible protein annotations in occurrence order."""
    return (
        origins(dataset)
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


def fragments(results: Path, *extra: str) -> pl.LazyFrame:
    # Parse complete labels only. Never relabel an isotope, loss or internal ion as intact.
    labels = r"^([by])([1-9][0-9]*)(?:[-](H2O|NH3))?(?:[+^]([1-9][0-9]*))?$"
    label = pl.col("annotation")
    value = pl.col("intensity")
    return pl.scan_parquet(results / "ms2.parquet", glob=False).select(
        "id",
        *extra,
        pl.col("mz").alias("Product.Mz"),
        (value / value.max().over("id")).alias("Relative.Intensity"),
        label.str.extract(labels, 1).alias("Fragment.Type"),
        label.str.extract(labels, 2).cast(pl.Int64).alias("Fragment.Series.Number"),
        label.str.extract(labels, 3).fill_null("noloss").alias("Fragment.Loss.Type"),
        label.str.extract(labels, 4).fill_null("1").cast(pl.Int64).alias("Fragment.Charge"),
    )
