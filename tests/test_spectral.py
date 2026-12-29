"""Offline data and command contracts. These tests never load a predictive model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from peptide_predictors.artifacts import checksum
from peptide_predictors.cli import main
from peptide_predictors.compact import candidates
from peptide_predictors.config import Fragments
from peptide_predictors.energy import NATIVE_KNOTS
from peptide_predictors.registry import MODELS
from peptide_predictors.spectral import (
    FILES,
    Curve,
    Scalar,
    Spectra,
    _scan,
    publish,
    select,
)


def test_library_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "tiny.fasta"
    path.write_text(">sp|P1|ONE_HUMAN\nAAAACLDKWGDIEFPPPFGR\n")
    cmd = ["library", "--fasta", str(path), "--profile", "hye", "--dry-run"]

    def dry(*args: Any) -> dict[str, Any]:
        chosen = [] if "--format" in args else ["--format", "diann"]
        main([*cmd, *chosen, *args])
        return json.loads(capsys.readouterr().out)

    default = dry()
    assert default["models"]["ms2"] == "altimeter"
    assert default["ms2_evaluations_per_precursor"] == 1
    grid = dry("--ms2-model", "prosit-2020-hcd", "--nce", "30", "--prepare-for", "mumdia")
    assert grid["fit_grid"] == [20, 28, 34, 41]
    assert grid["ms2_evaluations_per_precursor"] == 4
    assert grid["nce"] == 30
    assert set(grid["library"]["prepare_for"]) == {"diann", "mumdia"}
    assert dry("--ms2-model", "prosit-2020-hcd", "--fast")["ms2_evaluations_per_precursor"] == 1
    assert dry("--ms2-model", "ms2pip-hcd2021")["fit_grid"] is None
    config = tmp_path / "eight.json"
    config.write_text(
        json.dumps(
            {
                "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": "alphapeptdeep"}},
                "library": {"prepare_for": ["pioneer", "mumdia"]},
                "collision_energy": {"mode": "spline", "grid": [20, 23, 26, 29, 32, 35, 38, 41]},
            }
        )
    )
    assert dry("--config", str(config), "--format", "parquet")["ms2_evaluations_per_precursor"] == 8
    for flags in (
        ["--config", str(config), "--fast"],
        ["--fast", "--format", "parquet"],
        ["--ms2-model", "prosit-2020-hcd", "--nce", "16"],
        ["--fast", "--prepare-for", "pioneer"],
        ["--ms2-model", "bad"],
        ["--ms2-model", "ms2pip-hcd2021", "--nce", "30"],
    ):
        with pytest.raises(SystemExit) as error:
            dry(*flags)
        assert error.value.code == 2
    assert set(tmp_path.iterdir()) == {path, config}


def test_energy_specific_selection() -> None:
    data = pl.DataFrame(
        {
            "id": [2] * 5,
            "annotation": ["b2", "y3^2", "y4-H2O", "IY", "b2^2"],
            "mz": [150.0, 300.0, 310.0, 141.0, 98.0],
            "coefficients": [[1, 0, 0, 0], [0, 0, 0, 1], [1] * 4, [2] * 4, [2] * 4],
        }
    )
    f = Fragments(neutral_losses=[], min_mz=100, top_n=1)
    frame = candidates(data).with_columns(pl.lit(2).alias("id"))
    info = {
        "knots": NATIVE_KNOTS.astype(np.float32).tolist(),
        "grid": [20, 26, 35, 41],
        "kind": "fitted",
    }

    def ranked(nce: float) -> pl.DataFrame:
        return select(Curve(info, nce, False).evaluate(frame), f)

    assert ranked(21)["annotation"].item() == "b2"
    assert ranked(39)["annotation"].item() == "y3^2"
    assert ranked(39)["Relative.Intensity"].item() == 1
    with pytest.raises(ValueError, match="outside fitted"):
        ranked(19)
    with pytest.raises(ValueError, match="fixed spectrum"):
        Scalar({"nce": 29}, 28, False)
    with pytest.raises(ValueError, match="knots"):
        Curve(dict(info, knots=[0] * 8), 30, False)


def test_scan_does_not_split_spectrum(tmp_path: Path) -> None:
    path = tmp_path / "rows.parquet"
    n = 131072
    pl.DataFrame({"spectrum_id": [1] * (n - 1) + [2] * (n + 5) + [3]}).write_parquet(
        path, row_group_size=4567
    )
    groups = list(_scan(path))
    assert sum(len(g) for g in groups) == n * 2 + 5
    assert [v for g in groups for v in g["spectrum_id"].unique().to_list()] == [1, 2, 3]


def test_corrupt_library_rejected_before_export(tmp_path: Path) -> None:
    for name in FILES:
        (tmp_path / name).write_bytes(b"placeholder")
    doc: dict[str, Any] = {
        "format": "parquet",
        "library_version": 1,
        "files": {n: checksum(tmp_path / n) for n in FILES},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(doc))
    (tmp_path / "fragments.parquet").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        Spectra.read(tmp_path)
    doc["files"]["../unknown"] = "wrong"
    (tmp_path / "manifest.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="incomplete"):
        Spectra.read(tmp_path)


def test_candidate_validation_and_collisions(tmp_path: Path) -> None:
    ions = pl.DataFrame({"spectrum_id": [1, 2]})
    peaks = pl.DataFrame({"spectrum_id": [1], "intensity": [1.0], "mz": [50.0]})

    def check(*frames: pl.DataFrame) -> list[pl.DataFrame]:
        return list(
            Spectra(tmp_path, ions, frames, {"collision_energy": {"kind": "fixed"}}).checked()
        )

    with pytest.raises(ValueError, match="coverage"):
        check(peaks)
    with pytest.raises(ValueError, match="repeated"):
        check(peaks, peaks)
    with pytest.raises(ValueError, match="invalid fragment"):
        check(peaks.with_columns(pl.lit(float("nan")).alias("intensity")))
    src = tmp_path / "staged"
    src.write_text("new")
    dest = tmp_path / "existing"
    dest.write_text("user")
    with pytest.raises(FileExistsError):
        publish(src, dest)
    assert dest.read_text() == "user"


def test_rank_stable_across_spectrum_order_and_ties() -> None:
    frame = candidates(
        pl.DataFrame(
            {
                "id": [9, 9, 1, 1],
                "annotation": ["b2", "y3", "y4", "b4"],
                "mz": [150.0, 300.0, 310.0, 141.0],
                "intensity": [1.0, 1.0, 2.0, 2.0],
            }
        )
    ).with_columns(pl.col("spectrum_id").alias("id"))
    scored = Scalar({"nce": None}, 30, False).evaluate(frame)
    settings = Fragments(top_n=1)
    ranked = select(scored, settings)
    assert ranked["annotation"].to_list() == ["b2", "y4"]
    assert ranked.equals(
        pl.concat([select(g, settings) for g in scored.partition_by("id", maintain_order=True)])
    )


def test_interrupted_publication(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    src, dest = tmp_path / "stage", tmp_path / "dest"
    src.mkdir()
    (src / "data").touch()
    (src / "manifest.json").touch()
    original = os.link

    def interrupt(path: Path, target: Path) -> None:
        if path.name == "manifest.json":
            assert (dest / "data").exists()
            msg = "disk full"
            raise OSError(msg)
        original(path, target)

    monkeypatch.setattr(os, "link", interrupt)
    with pytest.raises(OSError, match="disk full"):
        publish(src, dest)
    assert not dest.exists()
    assert (src / "data").exists()


def test_curve_selection_skips_whole_decoy_batches() -> None:
    # One batch falls between requested IDs, another beyond the last requested ID.
    def batch(i: int) -> pl.DataFrame:
        data = pl.DataFrame(
            {"id": [i], "annotation": ["b2"], "mz": [170.0], "coefficients": [[1.0] * 4]}
        )
        return candidates(data)

    frames = [batch(1), pl.concat([batch(2), batch(3)]), batch(4), pl.concat([batch(5), batch(6)])]
    assert frames[-1].n_chunks() > 1
    ions = pl.DataFrame({"id": list(range(6)), "spectrum_id": list(range(1, 7))})
    meta = {
        "collision_energy": {
            "kind": "native",
            "knots": NATIVE_KNOTS.tolist(),
            "grid": [20, 26, 35, 41],
        }
    }
    source = Spectra(Path(), ions, frames, meta)
    selected = source.selected(ions[[0, 3]], Fragments(), 30)
    assert [frame["id"].to_list() for frame in selected] == [[0], [3]]


def test_stage4_defaults_and_overrides(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from peptide_predictors.library import _resolve

    def resolve(name: str, config: Any = None, fast: bool = False) -> Any:
        cfg = _resolve(config, "diann", fast, name, 30, None, None, None)
        return cfg.collision_energy

    fitted = {
        k: v["library_sampling"]
        for k, v in MODELS.items()
        if "ms2" in v["tasks"] and k not in ("ms2pip-hcd2021", "altimeter")
    }
    assert len(fitted) == 11
    assert fitted["prosit-2025-lac"] == fitted["prosit-2025-ptm1"]
    assert not {"altimeter", "ms2pip-hcd2021"} & {
        k for k, v in MODELS.items() if "library_sampling" in v
    }
    assert {name for name, spec in fitted.items() if not spec["four_point_passed"]} == {
        "alphapeptdeep",
        "unispec",
        "prosit-2026-metamorpheus",
    }
    explicit = tmp_path / "grid.json"
    eight = list(range(20, 42, 3))
    explicit.write_text(json.dumps({"collision_energy": {"mode": "spline", "grid": eight}}))
    for name, spec in fitted.items():
        candidate = spec["four_point_candidate"]
        assert len(candidate) == 4
        assert not set(candidate) & {21, 24, 27, 30, 33, 36, 39}
        assert spec["grid"] == resolve(name).grid == candidate
        assert resolve(name, explicit).grid == eight
        assert resolve(name, fast=True).mode == "fixed"
    assert resolve("prosit-2025-ptm2").grid == [20, 26, 34, 41]
    assert resolve("prosit-2026-metamorpheus").grid == [20, 28, 35, 41]
    fasta = tmp_path / "sample.fasta"
    fasta.write_text(">sp|P1|ONE_HUMAN\nAAAACLDKWGDIEFPPPFGR\n")
    main(
        [
            "library",
            "--fasta",
            str(fasta),
            "--dry-run",
            "--format",
            "diann",
            "--ms2-model",
            "unispec",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report["threads"].keys() == report["models"].keys()
    assert report["fit_grid"] == [20, 26, 32, 41]
    assert report["ms2_evaluations_per_precursor"] == 4


def test_empty_spectra(tmp_path: Path) -> None:
    data = pl.DataFrame({"spectrum_id": []}, schema={"spectrum_id": pl.Int64})
    data.write_parquet(tmp_path / "empty.parquet")
    assert list(_scan(tmp_path / "empty.parquet")) == []
    for name in FILES[:3]:
        (tmp_path / name).touch()
    spectra = Spectra(tmp_path, data, [data], {})
    with pytest.raises(ValueError, match="no candidate"):
        spectra.save(tmp_path / "empty")
    with pytest.raises(ValueError, match="outside spline"):
        Curve({"knots": NATIVE_KNOTS}, 60.0, False)
    spectra.meta = {"collision_energy": {"kind": "fixed", "nce": 30.0}}
    with pytest.raises(ValueError, match="ambiguous"):
        list(
            spectra.selected(pl.DataFrame({"id": [1, 2], "spectrum_id": [1, 1]}), Fragments(), 30.0)
        )
