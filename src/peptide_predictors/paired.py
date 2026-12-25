"""Generate and validate paired target/decoy inputs and intact b/y predictions."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import polars as pl

from .config import PredictionConfig
from .core import Peptide
from .library_fields import fragments, proteins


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

    def prepare(self, dataset: Path, stage: Path, stats: dict[str, Any]) -> Path:
        targets = pl.read_parquet(dataset / "precursors.parquet", glob=False)
        sequences = targets["sequence"].unique(maintain_order=True).to_list()
        orders = self.permutations(sequences, stage)
        taken = {s.replace("I", "L") for s in sequences}
        for seq, order in orders.items():
            key = "".join(seq[i] for i in order).replace("I", "L")
            if key in taken:
                raise ValueError(f"colliding decoy for {seq}")
            taken.add(key)
        inputs = paired_inputs(targets, orders)
        stats["unpairable_targets"] = targets.height - inputs.height // 2
        path = stage / "pairs.parquet"
        inputs.write_parquet(path)
        return path

    def write(
        self,
        dataset: Path,
        projected: Path,
        results: Path,
        target: Path,
        provenance: dict[str, Any],
    ) -> None:
        energy = provenance["collision_energy"]
        extra = (
            ["coefficients", "knots"] if self.retain_splines and energy["kind"] != "fixed" else []
        )
        rank = "Relative.Intensity"
        if energy["ranking"] == "area":
            rank = "energy_score"
            extra.append(rank)
        peaks = fragments(results, *extra).collect()
        if peaks.height != provenance["fragments"] or any(peaks.null_count().row(0)):
            raise ValueError("native libraries require annotated b/y ions")
        if not peaks.select(
            pl.all_horizontal(
                pl.col("Fragment.Loss.Type") == "noloss",
                pl.col("Product.Mz").is_finite(),
                pl.col("Product.Mz") > 0,
                pl.col("Relative.Intensity").is_finite(),
                pl.col("Relative.Intensity").is_between(0, 1),
            ).all()
        ).item():
            raise ValueError("native libraries require finite, intact b/y ions")
        ions = pl.read_parquet(projected, glob=False).with_columns(
            (pl.col("id") // 2).alias("pair"), (pl.col("id") % 2 == 1).alias("decoy")
        )
        rt = pl.read_parquet(results / "rt.parquet", glob=False).select("id", "rt")
        ions = ions.join(rt, on="id", how="inner", validate="1:1").join(
            peaks.group_by("id").len(name="n_fragments"), on="id", validate="1:1"
        )
        if ions.height != rt.height or ions.height != peaks["id"].n_unique():
            raise ValueError("inconsistent prediction IDs")
        if (results / "im.parquet").exists():
            ions = ions.join(
                pl.read_parquet(results / "im.parquet", glob=False).select(
                    "id", "predicted_im", "ccs"
                ),
                on="id",
                how="left",
                validate="1:1",
            )
            if not ions.select(
                pl.all_horizontal(
                    pl.col("predicted_im").is_finite(),
                    pl.col("predicted_im") > 0,
                    pl.col("ccs").is_finite(),
                    pl.col("ccs") > 0,
                )
                .fill_null(False)
                .all()
            ).item():
                raise ValueError("invalid or missing mobility")
        else:
            provenance["mobility"] = "absent"
        if not ions["rt"].is_finite().fill_null(False).all():
            raise ValueError("invalid or missing RT")
        # A model filter can remove just one partner, e.g. for too few peaks.
        ions = complete_pairs(ions)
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
            ions.select("id", "candidate_id", pl.col("sequence").str.len_chars().alias("length")),
            on="id",
            validate="m:1",
        ).sort("candidate_id", rank, descending=[False, True], maintain_order=True)
        if (peaks["Fragment.Series.Number"] >= peaks["length"]).any():
            raise ValueError("fragment ordinal outside peptide")
        provenance.update(
            targets=ions.height // 2,
            decoys=ions.height // 2,
            filtered_pairs=provenance["digest"]["counts"]["precursors"]
            - provenance["unpairable_targets"]
            - ions.height // 2,
            precursors=ions.height,
            fragments=peaks.height,
        )
        target.mkdir()
        self.export(dataset, ions, peaks, target, provenance)
        (target / "manifest.json").write_text(json.dumps(provenance, indent=2) + "\n")

    @abstractmethod
    def export(
        self,
        dataset: Path,
        ions: pl.DataFrame,
        peaks: pl.DataFrame,
        target: Path,
        provenance: dict[str, Any],
    ) -> None:
        """Serialize the validated native library."""
