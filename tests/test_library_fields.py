from __future__ import annotations

from typing import TYPE_CHECKING

from peptide_predictors.library_fields import proteins

if TYPE_CHECKING:
    from pathlib import Path


def test_ordered_origins(dataset: Path) -> None:
    result = proteins(dataset).collect().row(0, named=True)
    assert result["Protein.Ids"] == "P1;other"
    assert result["Genes"] == "Alpha"
    assert result["Proteotypic"] == 0
