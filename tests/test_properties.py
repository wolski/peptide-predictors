"""Verify worker dispatch, target joins and restart after a property error."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
import runpy
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import polars as pl
import pytest

from peptide_predictors import artifacts, ce, checkpoint, generation, properties
from peptide_predictors.library import Digestion, library

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("damage", [True, False])
def test_failed_rt(
    synthetic: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    workers: list[int],
    damage: bool,
) -> None:
    out = tmp_path / "out"
    work = tmp_path / "out.work"
    start = checkpoint._launch

    def fail(root: Path, path: Path, task: str, count: int) -> Any:
        if task == "rt":
            return Mock(poll=Mock(return_value=1))
        return start(root, path, task, count)

    def build(*, resume: bool) -> None:
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            out_lib=out,
            format="parquet",
            ms2_model="prosit-2020-hcd",
            resume=resume,
        )

    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_launch", fail)
        with pytest.raises(ValueError, match="failed verification"):
            build(resume=False)
    assert (work / "predicted.json").is_file()
    assert (work / "im.json").is_file()
    assert not out.exists()
    with pytest.raises(ValueError, match="digestion arguments"):
        library(
            fasta=[synthetic],
            out_lib=out,
            format="parquet",
            ms2_model="prosit-2020-hcd",
            resume=True,
        )
    if damage:
        (work / "coefficients.parquet").unlink()
    merge = Mock(wraps=ce.merge)
    monkeypatch.setattr(ce, "merge", merge)
    build(resume=True)
    assert workers == list(range(4))
    assert json.loads((out / "manifest.json").read_text())["reused_ce_indices"] == workers
    assert merge.call_count == int(damage)


def test_join(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    artifacts.write(tmp_path / "manifest.json", {})
    monkeypatch.setattr(properties, "identity", Mock(return_value="key"))
    pool = checkpoint.Workers(tmp_path, {"targets": 2, "schedule": {}}, {"im": tmp_path})
    pairs = pl.DataFrame({"pair": [1, 2, 1]})
    with pytest.raises(ValueError, match="unverified"):
        properties.attach(pool, pairs)
    for ids, values, error in [
        ([1, 1], [1.0, 2.0], "target IDs"),
        ([1, 3], [1.0, 2.0], "invalid"),
        ([1, 2], [1.0, float("nan")], "invalid"),
        ([1, 2], [0.0, 2.0], "invalid"),
    ]:
        pl.DataFrame({"id": ids, "predicted_im": values, "ccs": values}).write_parquet(
            tmp_path / "im.parquet"
        )
        artifacts.complete(tmp_path, "im", "key")
        with pytest.raises(ValueError, match=error):
            properties.attach(pool, pairs)


def test_predict_checks(tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    meta: dict[str, Any] = {
        "settings": {
            "predictors": {"rt": {"calibration": str(synthetic)}},
            "runtime": {"sort_by_length": "never"},
        },
        "calibration_sha256": "stale",
        "models": {"rt": "deeplc"},
        "batch_sizes": {"rt": 1},
    }
    progress = artifacts.Progress(tmp_path, "rt", 1, 3)
    with pytest.raises(ValueError, match="calibration changed"):
        properties.predict(tmp_path, "rt", tmp_path, meta, progress)
    meta["calibration_sha256"] = None
    pl.DataFrame({"id": [1], "peptidoform": ["PEPTIDE"]}).write_parquet(
        tmp_path / "targets.parquet"
    )
    batch = pl.DataFrame({"id": [1], "rt": [20.0]}).to_arrow()
    monkeypatch.setattr(generation, "_batches", Mock(return_value=[batch, batch]))
    with pytest.raises(ValueError, match="incomplete"):
        properties.predict(tmp_path, "rt", tmp_path, meta, progress)
    assert not (tmp_path / "rt.parquet").exists()


@pytest.mark.parametrize("task", ["ce-01", "rt"])
def test_entry(task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, properties.__name__)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(sys, "argv", [properties.__name__, str(tmp_path), str(tmp_path), task])
    with pytest.raises(FileNotFoundError, match="manifest"):
        runpy.run_module(properties.__name__, run_name="__main__")
