"""Write predicted targets using the DIA-NN 2.7 fragment-level Parquet schema."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from .library_fields import proteins

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from .config import PredictionConfig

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


def _ions(dataset: Path, projected: pl.DataFrame) -> pl.DataFrame:
    im = pl.col("predicted_im") if "predicted_im" in projected else pl.lit(0.0)
    return (
        projected.lazy()
        .select(
            "id",
            "form_id",
            "Modified.Sequence",
            "Stripped.Sequence",
            "Precursor.Charge",
            "Precursor.Mz",
            pl.col("rt").alias("RT"),
            im.alias("IM"),
        )
        .join(proteins(dataset), on="form_id", how="left", validate="m:1")
        .with_columns(
            pl.concat_str("Modified.Sequence", "Precursor.Charge").alias("Precursor.Id"),
            pl.col("Protein.Ids").alias("Protein.Group"),
        )
        .collect()
        .sort("id")
    )


def _rows(peaks: pl.DataFrame, ions: pl.DataFrame) -> pl.DataFrame:
    keys = peaks["id"].unique()
    subset = ions[ions["id"].search_sorted(keys)]
    return (
        peaks.join(subset, on="id", how="left", validate="m:1", maintain_order="left")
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


def _original_order(
    dataset: Path, batches: Iterable[pl.DataFrame], path: Path
) -> Iterator[pl.DataFrame]:
    """Restore the target order of a repacked library after ranking whole spectra."""
    from contextlib import ExitStack

    with ExitStack() as stack:
        writer = None
        for peaks in batches:
            grouped = (
                peaks.select(
                    "spectrum_id",
                    "id",
                    "Product.Mz",
                    "Relative.Intensity",
                    "Fragment.Type",
                    "Fragment.Charge",
                    "Fragment.Series.Number",
                    "Fragment.Loss.Type",
                )
                .group_by("spectrum_id", maintain_order=True)
                .agg(pl.struct(pl.exclude("spectrum_id")).alias("fragments"))
                .to_arrow()
            )
            if writer is None:
                writer = stack.enter_context(
                    pq.ParquetWriter(path, grouped.schema, compression="zstd")
                )
            writer.write_table(grouped)
    if writer is not None:
        index = pl.scan_parquet(dataset / "spectra.parquet", glob=False).select(
            "spectrum_id", "original"
        )
        groups = pl.scan_parquet(path, glob=False).join(index, on="spectrum_id").sort("original")
        for frame in groups.collect_batches(chunk_size=8192, engine="streaming"):
            yield (
                frame.select("fragments")
                .explode("fragments", empty_as_null=False)
                .unnest("fragments")
            )


def write_library(
    dataset: Path,
    projected: pl.DataFrame,
    batches: Iterable[pl.DataFrame],
    target: Path,
    provenance: dict[str, Any],
) -> None:
    """Feed both live and saved batches to the same target-only writer."""
    ions = _ions(dataset, projected)
    if "repacked_from" in provenance:
        batches = _original_order(dataset, batches, target.parent / "diann-selected.parquet")
    schema = pa.schema(_COLUMNS)
    rows = count = 0
    with pq.ParquetWriter(target, schema, compression="zstd", store_schema=False) as writer:
        for peaks in batches:
            batch = _rows(peaks, ions)
            count += peaks["id"].n_unique()
            if batch["Fragment.Type"].null_count():
                msg = "DIA-NN export requires b/y ions with supported charges and losses"
                raise ValueError(msg)
            if any(batch.null_count().row(0)):
                msg = "missing precursor, protein or prediction in library join"
                raise ValueError(msg)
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
                msg = "invalid signal, RT, mobility or fragment in library"
                raise ValueError(msg)
            writer.write_table(batch.to_arrow().cast(schema))
            rows += batch.height
        if "export_selection" in provenance:
            provenance["filtered_targets"] = (
                provenance["export_selection"]["selected_targets"] - count
            )
        provenance.update(precursors=count, targets=count, decoys=0, fragments=rows)
        writer.add_key_value_metadata({"peptide-predictors": json.dumps(provenance)})
    if not rows:
        msg = "empty spectral library"
        raise ValueError(msg)


class Diann:
    """Export target fragments to the DIA-NN Parquet schema."""

    retain_splines = False

    def configure(self, cfg: PredictionConfig) -> None:
        """Check fragment settings and apply the native writer defaults."""
        if set(cfg.fragments.ion_types or []) - {"b", "y"}:
            msg = "DIA-NN export supports only b/y ions"
            raise ValueError(msg)
        cfg.fragments.ion_types = cfg.fragments.ion_types or ["b", "y"]

    def validate(self, path: Path) -> None:
        """Check the output path and prerequisites before prediction."""
        if path.suffix != ".parquet":
            msg = "--out-lib must name a new .parquet file"
            raise ValueError(msg)

    write = staticmethod(write_library)
