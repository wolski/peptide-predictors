"""Only identical selections and inputs can share cached predictions."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from peptide_predictors import prepared
from peptide_predictors.library import Digestion, _producer, library

if TYPE_CHECKING:
    from pathlib import Path


def test_shared(tmp_path: Path, synthetic: Path) -> None:
    dataset = tmp_path / "dataset"
    _producer("precursors", "--fasta", str(synthetic), "--profile", "hye", "--out", dataset)
    prepared.receipt(dataset)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="either"):
        library(fasta=[synthetic], digest_dir=dataset, format="diann")
    with pytest.raises(ValueError, match="either"):
        library(digest_dir=dataset, digestion=Digestion(profile="mumdia"), format="diann")
    library(digest_dir=dataset, format="diann", dry_run=True)
    for i in range(2):
        out = tmp_path / f"saved{i}"
        library(digest_dir=dataset, out_lib=out, format="parquet", shared_cache=cache)
        meta = json.loads((out / "manifest.json").read_text())
        assert meta["shared_properties"] == {"rt": bool(i), "im": bool(i)}
    assert len(list(cache.glob("*/targets.parquet"))) == 1
    (dataset / "precursors.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="digest checksum"):
        prepared.digest(dataset)
    (dataset / "producer.json").write_text("{}")
    with pytest.raises(ValueError, match="incompatible"):
        prepared.digest(dataset)
