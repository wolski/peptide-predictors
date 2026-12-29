from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import polars as pl
import pytest

from peptide_predictors.config import PredictionConfig
from peptide_predictors.library import Digestion, library
from peptide_predictors.pioneer import Pioneer

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock


def test_julia_exit_and_encoding_limits(tmp_path: Path, julia: MagicMock) -> None:
    writer = Pioneer()
    julia.side_effect = None
    julia.return_value.returncode = 12
    with pytest.raises(ValueError, match="Julia exit 12"):
        writer.permutations(["AAAK"], tmp_path)
    with pytest.raises(ValueError, match="up to 63"):
        writer.permutations(["A" * 64], tmp_path)
    cfg = PredictionConfig()
    cfg.fragments.top_n = 32
    with pytest.raises(ValueError, match="top_n"):
        writer.configure(cfg)
    ions = pl.DataFrame({"charge": [8]})
    with pytest.raises(ValueError, match="compact"):
        writer.export(tmp_path, ions, pl.LazyFrame(), tmp_path, {})
    with pytest.raises(ValueError, match="fully specific"):
        writer.export(
            tmp_path,
            pl.DataFrame({"charge": [2], "n_fragments": [6]}),
            pl.LazyFrame({"Fragment.Charge": [1]}),
            tmp_path,
            {"digest": {"request": {"digestion": {"specificity": "semi"}}}},
        )


def test_fixed_pioneer(synthetic: Path, tmp_path: Path, julia: MagicMock) -> None:
    path = tmp_path / "fixed.poin"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="pioneer",
        out_lib=path,
        fast=True,
    )
    assert json.loads((path / "manifest.json").read_text())["collision_energy"]["kind"] == "fixed"
    assert julia.call_count == 2


def test_failed_curve_reload(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, julia: MagicMock
) -> None:
    from peptide_predictors import pioneer

    original = pl.LazyFrame.collect_batches

    def tiny_batches(self: pl.LazyFrame, **kwargs: Any) -> Any:
        return original(self, chunk_size=5)

    monkeypatch.setattr(pl.LazyFrame, "collect_batches", tiny_batches)
    monkeypatch.setattr(pioneer.np, "allclose", Mock(return_value=False))
    with pytest.raises(ValueError, match="mismatch after reload"):
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            format="pioneer",
            out_lib=tmp_path / "bad.poin",
        )
    assert julia.call_count == 2


def test_pioneer_checks_ordinal(tmp_path: Path, peaks: pl.DataFrame) -> None:
    ions = pl.DataFrame(
        {
            "id": [1, 2],
            "candidate_id": [0, 1],
            "sequence": ["ABK", "BAK"],
            "charge": [2, 2],
            "n_fragments": [1, 1],
        }
    )
    with pytest.raises(ValueError, match="ordinal"):
        Pioneer().export(
            tmp_path,
            ions,
            peaks.lazy().with_columns(pl.lit(3).alias("Fragment.Series.Number")),
            tmp_path,
            {"digest": {"request": {"digestion": {"specificity": "full"}}}},
        )
