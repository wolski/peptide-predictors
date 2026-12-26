from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pytest

from peptide_predictors.diann import write_library

if TYPE_CHECKING:
    from pathlib import Path


def test_reject_incomplete_export(dataset: Path, peaks: pl.DataFrame) -> None:
    ions = pl.DataFrame(
        {
            "id": [1, 2],
            "form_id": [1, 1],
            "Modified.Sequence": ["AK", "AK"],
            "Stripped.Sequence": ["AK", "AK"],
            "Precursor.Charge": [2, 3],
            "Precursor.Mz": [220.0, 190.0],
            "rt": [5.0, 5.0],
        }
    )
    for change, msg in [
        ({"Fragment.Type": None}, "requires b/y"),
        ({"Product.Mz": None}, "missing"),
        ({"Fragment.Series.Number": 3}, "invalid"),
    ]:
        with pytest.raises(ValueError, match=msg):
            write_library(
                dataset, ions, [peaks.with_columns(**change)], dataset / "bad.parquet", {}
            )
    with pytest.raises(ValueError, match="empty"):
        write_library(dataset, ions, [], dataset / "empty.parquet", {})
