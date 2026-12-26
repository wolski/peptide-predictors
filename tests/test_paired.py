from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import polars as pl
import pytest

from peptide_predictors.mumdia import MuMDIA

if TYPE_CHECKING:
    from pathlib import Path


def test_unpairable_and_collision(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writer = MuMDIA()
    data = pl.DataFrame({"sequence": ["AAK"], "form_id": [1], "peptidoform": ["AAK"]})
    with pytest.raises(ValueError, match="non-colliding"):
        writer.partners(data, tmp_path)
    monkeypatch.setattr(writer, "permutations", Mock(return_value={"AAK": [1, 0, 2]}))
    with pytest.raises(ValueError, match="colliding"):
        writer.partners(data, tmp_path)


def test_invalid_pairs(dataset: Path, peaks: pl.DataFrame) -> None:
    ions = pl.DataFrame(
        {
            "id": [1, 2],
            "form_id": [1, 1],
            "sequence": ["ABK", "BAK"],
            "pair": [1, 1],
            "decoy": [False, True],
            "precursor_mz": [500.0, 500.0],
        }
    )
    for prec, frags, msg in [
        (ions, peaks.with_columns(pl.lit("H2O").alias("Fragment.Loss.Type")), "intact"),
        (ions, peaks.head(1), "complete pairs"),
        (ions.with_columns(pl.lit(3, dtype=pl.Int64).alias("form_id")), peaks, "protein origin"),
        (ions, peaks.with_columns(pl.lit(3).alias("Fragment.Series.Number")), "ordinal"),
    ]:
        with pytest.raises(ValueError, match=msg):
            MuMDIA().write(dataset, prec, [frags], dataset / "bad", {})
