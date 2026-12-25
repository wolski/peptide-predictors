"""Generate and validate paired target/decoy inputs and intact b/y predictions."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import polars as pl
import pyarrow.parquet as pq

from .config import PredictionConfig
from .core import Peptide
from .library_fields import proteins


def permute(text: str, order: list[int]) -> str:
    """Move localized modifications with their residue and keep the N-terminal group."""
    p = Peptide.parse(text)
    if sorted(order) != list(range(len(p.sequence))) or order[-1] != len(order) - 1:
        raise ValueError(f"invalid decoy permutation for {text}")
    return (f"[UNIMOD:{p.nterm}]-" if p.nterm else "") + "".join(
        p.sequence[i] + (f"[UNIMOD:{p.mods[i]}]" if i in p.mods else "") for i in order
    )


def paired_inputs(targets: pl.DataFrame, permutations: dict[str, list[int]]) -> pl.DataFrame:
    """Apply one permutation to all charge states and forms of each base sequence."""
    forms = targets.unique("form_id", maintain_order=True)
    decoys = [
        permute(form, order) if (order := permutations.get(seq)) is not None else None
        for seq, form in forms.select("sequence", "peptidoform").iter_rows()
    ]
    mapping = forms.select("form_id").with_columns(pl.Series("partner", decoys, dtype=pl.String))
    kept = targets.join(mapping.drop_nulls(), on="form_id", validate="m:1", maintain_order="left")
    if kept.is_empty():
        raise ValueError("no non-colliding target/decoy pairs")
    # Only the chemical identity, charge and mass are passed to the predictor.
    # Both members refer to the target form for protein origin lookup.
    fields = ["form_id", "charge", "precursor_mz"]
    return pl.concat(
        [
            kept.select((pl.col("id") * 2).alias("id"), "peptidoform", *fields),
            kept.select(
                (pl.col("id") * 2 + 1).alias("id"), pl.col("partner").alias("peptidoform"), *fields
            ),
        ]
    )


def complete_pairs(ions: pl.DataFrame) -> pl.DataFrame:
    """Retain whole pairs and order them by exact target m/z, including mass ties."""
    # The producer recomputes the ion mass in sequence order. A permutation can
    # differ by a rounding bit. Preserve the target's value before sorting.
    return (
        ions.filter(pl.len().over("pair") == 2)
        .sort("id")
        .with_columns(pl.col("precursor_mz").first().over("pair"))
        .sort("precursor_mz", "pair", "decoy")
    )


class PairedWriter(ABC):
    """Native formats carry whole pairs. Never export an unmatched precursor."""

    retain_splines = False

    def configure(self, cfg: PredictionConfig) -> None:
        if set(cfg.fragments.ion_types or []) - {"b", "y"} or cfg.fragments.neutral_losses:
            raise ValueError("native libraries require intact b/y ions")
        cfg.fragments.ion_types = cfg.fragments.ion_types or ["b", "y"]
        cfg.fragments.neutral_losses = []

    @abstractmethod
    def permutations(self, sequences: list[str], stage: Path) -> dict[str, list[int]]:
        """Return a zero-based order for every base sequence admitting a decoy."""

    def partners(self, targets: pl.DataFrame, stage: Path) -> pl.DataFrame:
        sequences = targets["sequence"].unique(maintain_order=True).to_list()
        orders = self.permutations(sequences, stage)
        taken = {s.replace("I", "L") for s in sequences}
        for seq, order in orders.items():
            key = "".join(seq[i] for i in order).replace("I", "L")
            if key in taken:
                raise ValueError(f"colliding decoy for {seq}")
            taken.add(key)
        return (
            paired_inputs(targets, orders)
            .filter(pl.col("id") % 2 == 1)
            .select(
                (pl.col("id") // 2).alias("pair"),
                "peptidoform",
                "form_id",
                "charge",
                "precursor_mz",
            )
        )

    def write(
        self,
        dataset: Path,
        projected: pl.DataFrame,
        batches: Iterable[pl.DataFrame],
        target: Path,
        provenance: dict[str, Any],
    ) -> None:
        """Sort selected peaks across batches for native, pair-ordered formats."""
        from contextlib import ExitStack

        selected = target.parent / "selected.parquet"
        fields = [
            "id",
            "Product.Mz",
            "Relative.Intensity",
            "Fragment.Type",
            "Fragment.Series.Number",
            "Fragment.Charge",
            "score",
            "source_order",
        ]
        if self.retain_splines and provenance["collision_energy"]["kind"] != "fixed":
            fields.append("coefficients")
        with ExitStack() as stack:
            writer = None
            for peaks in batches:
                if (peaks["Fragment.Loss.Type"] != "noloss").any():
                    raise ValueError("native libraries require intact b/y ions")
                table = peaks.select(fields).to_arrow()
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(selected, table.schema, compression="zstd")
                    )
                writer.write_table(table)
            if writer is None:
                raise ValueError("no fragments after filtering")
        peaks = pl.scan_parquet(selected, glob=False)
        sizes = peaks.group_by("id").len(name="n_fragments").collect()
        ions = complete_pairs(projected.join(sizes, on="id", validate="1:1"))
        if not ions.height:
            raise ValueError("no complete pairs after prediction filtering")
        ions = ions.join(
            proteins(dataset).collect(),
            on="form_id",
            how="left",
            validate="m:1",
            maintain_order="left",
        ).with_row_index("candidate_id")
        if ions["Protein.Ids"].null_count():
            raise ValueError("missing protein origin")
        peaks = peaks.join(
            ions.lazy().select(
                "id", "candidate_id", pl.col("sequence").str.len_chars().alias("length")
            ),
            on="id",
            validate="m:1",
        ).sort("candidate_id", "score", "source_order", descending=[False, True, False])
        if (
            peaks.select((pl.col("Fragment.Series.Number") >= pl.col("length")).any())
            .collect()
            .item()
        ):
            raise ValueError("fragment ordinal outside peptide")
        provenance.update(
            targets=ions.height // 2,
            decoys=ions.height // 2,
            filtered_pairs=(projected.height - ions.height) // 2,
            precursors=ions.height,
            fragments=ions["n_fragments"].sum(),
        )
        target.mkdir()
        self.export(dataset, ions, peaks, target, provenance)
        (target / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")

    @abstractmethod
    def export(
        self,
        dataset: Path,
        ions: pl.DataFrame,
        peaks: pl.LazyFrame,
        target: Path,
        provenance: dict[str, Any],
    ) -> None: ...
