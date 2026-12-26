from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from peptide_predictors.library import Digestion, library

if TYPE_CHECKING:
    from pathlib import Path


def test_fast_mumdia(synthetic: Path, tmp_path: Path) -> None:
    out = tmp_path / "paired"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="mumdia",
        out_lib=out,
        fast=True,
        ms2_model="unispec",
    )
    assert not (tmp_path / "paired.library").exists()
    assert pl.read_parquet(out / "lib_fragments.parquet")["cardinality"].unique().to_list() == [3]
    assert (
        pl.read_parquet(out / "lib_precursors.parquet")["protein"].to_list()
        == ["ONE_HUMAN", "DECOY_ONE_HUMAN"] * 3
    )


@pytest.mark.parametrize("fast", [True, False])
def test_failed_export_retains_only_saved_predictions(
    synthetic: Path, tmp_path: Path, fast: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="no fragments"):
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            format="mumdia",
            out_lib=tmp_path / "paired",
            fast=fast,
            min_fr_mz=900,
        )
    assert not (tmp_path / "paired").exists()
    assert (tmp_path / "paired.library").exists() != fast
    assert ("Retry with export" in capsys.readouterr().err) != fast
