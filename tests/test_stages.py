"""Exercise independent stages and the public file protocol with inert models."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from typing import TYPE_CHECKING
from unittest.mock import Mock

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from peptide_predictors import checkpoint, cli, generation, stages
from peptide_predictors.library import Digestion, _producer, library

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def dataset(tmp_path: Path, synthetic: Path) -> Path:
    folder = tmp_path / "digest"
    _producer("precursors", "--fasta", synthetic, "--profile", "hye", "--out", folder)
    return folder


def test_native(
    tmp_path: Path, synthetic: Path, dataset: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src, rt, im, ms, lib, ref = (tmp_path / x for x in ("src", "rt", "im", "ms", "lib", "ref"))
    library(fasta=[synthetic], digestion=Digestion(profile="hye"), out_lib=ref, format="parquet")
    assert cli.main(["prepare", "--digest-dir", str(dataset), "--out", str(src)]) == 0
    cli.rt(src, rt, prepared=True, batch_size=4)
    cli.im(src, im, prepared=True)
    cli.ms2(src, ms, prepared=True)
    with pytest.raises(ValueError, match="do not match"):
        stages._check_pairs(pl.read_parquet(ms / "pairs.parquet").slice(1), src)
    monkeypatch.setattr(generation, "verify", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="mobility"):
        stages.assemble(prepared=src, rt=rt, ms2=ms, out_lib=lib)
    with pytest.raises(ValueError, match="damaged"):
        stages.fit(ms2=ms, out=lib)
    stages.assemble(prepared=src, rt=rt, im=im, ms2=ms, out_lib=lib)
    for file in (
        "coefficients.parquet",
        "spectra.parquet",
        "fragments.parquet",
        "annotations.parquet",
    ):
        assert (ms / file).samefile(lib / file)
    for path in ref.glob("*.parquet"):
        assert_frame_equal(
            pl.read_parquet(path), pl.read_parquet(lib / path.name), check_exact=True
        )
    with monkeypatch.context() as patch:
        original = stages._read

        def corrupt(folder: Path, task: str, selection: str | None = None) -> dict[str, object]:
            record = original(folder, task, selection)
            if task == "fragments":
                (folder / "spectra.parquet").unlink()
                pl.DataFrame({"spectrum_id": [-1]}).write_parquet(folder / "spectra.parquet")
            return record

        patch.setattr(stages, "_read", corrupt)
        with pytest.raises(ValueError, match="incomplete spectrum index"):
            stages.assemble(prepared=src, rt=rt, im=im, ms2=ms, out_lib=tmp_path / "bad_index")
    (ms / "spectra.parquet").unlink()
    (ms / "spectra.parquet").hardlink_to(lib / "spectra.parquet")
    (rt / "rt.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="checksum"):
        stages.assemble(prepared=src, rt=rt, im=im, ms2=ms, out_lib=tmp_path / "failed")


def test_samples(
    tmp_path: Path, dataset: Path, workers: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    src, raw, rep, fit = (tmp_path / x for x in ("src", "raw", "rep", "fit"))
    stages.prepare(digest_dir=dataset, out=src)
    name = "prosit-2020-hcd"
    with pytest.raises(ValueError, match="unsafe"):
        cli.ms2(src, raw, prepared=True, resume=True)
    with pytest.raises(ValueError, match="batch size"):
        cli.ms2(src, rep, prepared=True, layout=raw, nce=28, batch_size=10)
    with pytest.raises(ValueError, match="single-file"):
        cli.ms2(src, raw)
    with pytest.raises(ValueError, match="together"):
        cli.ms2(src, raw, prepared=True, nce=26)
    with monkeypatch.context() as patch:
        patch.setattr(generation, "_execute", Mock(side_effect=RuntimeError))
        with pytest.raises(RuntimeError):
            cli.ms2(src, raw, model=name, prepared=True)
    with monkeypatch.context() as patch:
        restore = checkpoint.restore

        def wrong(*args: object) -> dict[str, object]:
            (raw / "targets.parquet").unlink()
            (raw / "targets.parquet").write_bytes(b"changed")
            return {}

        patch.setattr(checkpoint, "restore", wrong)
        with pytest.raises(ValueError, match="different selected"):
            cli.ms2(src, raw, model=name, prepared=True, resume=True)
        (raw / "targets.parquet").write_bytes((src / "targets.parquet").read_bytes())
        patch.setattr(checkpoint, "restore", restore)
    cli.ms2(src, raw, model=name, prepared=True, resume=True)
    assert sorted(workers) == [0, 1, 2, 3]
    with pytest.raises(FileExistsError, match="completed"):
        cli.ms2(src, raw, prepared=True, resume=True)
    meta = stages._read(raw, "samples")["meta"]
    grid = meta["collision_energy"]["grid"]
    before = {f: f.read_bytes() for f in raw.rglob("*") if f.is_file()}
    with pytest.raises(ValueError, match="weights"):
        cli.ms2(src, rep, model="altimeter", prepared=True, layout=raw, nce=grid[1])
    cli.ms2(src, rep, prepared=True, layout=raw, nce=grid[1] + 1, replace_nce=grid[1])
    monkeypatch.setattr(generation, "verify", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="duplicate"):
        stages.fit(ms2=raw, out=fit, sample=[rep, rep])
    stages.fit(ms2=raw, out=fit, sample=[rep])
    assert before == {f: f.read_bytes() for f in raw.rglob("*") if f.is_file()}
    assert stages._read(fit, "fragments")["meta"]["collision_energy"]["grid"][1] == grid[1] + 1
    receipt = raw / "ce-00/complete.json"
    receipt.write_text(receipt.read_text() + " ")
    with pytest.raises(ValueError, match="invalid energy"):
        stages.fit(ms2=raw, out=tmp_path / "altered")
    (raw / "ce-00/intensities.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="invalid energy"):
        stages.fit(ms2=raw, out=tmp_path / "bad")


def test_explicit_grid(tmp_path: Path, dataset: Path, workers: list[int]) -> None:
    src, rt, ms, fit, lib = (tmp_path / x for x in ("src", "rt", "ms", "fit", "lib"))
    cfg = tmp_path / "config.json"
    cfg.write_text(
        json.dumps(
            {
                "predictors": {"rt": {"model": "chronologer"}, "ms2": {"model": "prosit-2020-hcd"}},
                "collision_energy": {"mode": "spline", "grid": list(range(20, 42, 3))},
            }
        )
    )
    stages.prepare(digest_dir=dataset, out=src, config=cfg)
    with pytest.raises(ValueError, match="disabled"):
        cli.im(src, rt, prepared=True)
    reference = tmp_path / "rt.parquet"
    pl.DataFrame({"peptidoform": ["PEPTIDEK", "LEPTIDEK"], "rt_minutes": [2.0, 4.0]}).write_parquet(
        reference
    )
    cli.rt(src, rt, prepared=True, model="deeplc", calibration=reference)
    reference.unlink()
    cli.ms2(src, ms, prepared=True)
    assert sorted(workers) == list(range(8))
    stages.fit(ms2=ms, out=fit)
    stages.assemble(prepared=src, rt=rt, ms2=fit, out_lib=lib)
    assert "predicted_im" not in pl.read_parquet(lib / "precursors.parquet")


def test_fixed(tmp_path: Path, dataset: Path) -> None:
    src, raw, rt, im, lib = (tmp_path / x for x in ("sel", "raw", "rt", "im", "final"))
    cfg = tmp_path / "settings.json"
    cfg.write_text(json.dumps({"collision_energy": {"mode": "fixed"}}))
    stages.prepare(digest_dir=dataset, out=src, config=cfg)
    cli.ms2(src, raw, prepared=True, model="prosit-2020-hcd")
    cli.rt(src, rt, prepared=True)
    cli.im(src, im, prepared=True)
    stages.assemble(prepared=src, rt=rt, im=im, ms2=raw, out_lib=lib)
    assert "intensity" in pl.read_parquet(lib / "intensity.parquet")


def test_ms2_defaults(tmp_path: Path, dataset: Path) -> None:
    folder = tmp_path / "default"
    stages.prepare(
        digest_dir=dataset, out=folder, ms2_model="prosit-2020-hcd", prepare_for=["mumdia"]
    )
    source = stages._read(folder, "prepared")
    cfg = stages._config(source, "ms2", "ms2pip-hcd2021", None)
    assert cfg.fragments.charges == [1]
    assert cfg.collision_energy.mode == "fixed"
    assert cfg.library.prepare_for == ["mumdia"]
    source["overrides"] = {"fragments": {"charges": [1, 2]}}
    with pytest.raises(ValueError, match="fragment charge"):
        stages._config(source, "ms2", "ms2pip-hcd2021", None)
    grid = [20, 23, 26, 29, 32, 35, 38, 41]
    source["overrides"] = {"collision_energy": {"mode": "spline", "grid": grid}}
    assert stages._config(source, "ms2", "unispec", None).collision_energy.grid == grid


def test_instruments_share_properties(tmp_path: Path, dataset: Path) -> None:
    folders = [tmp_path / name for name in ("lumos", "timstof")]
    config = tmp_path / "timstof.json"
    config.write_text(json.dumps({"instrument": {"name": "timsTOF", "nce": 35}}))
    for folder, settings in zip(folders, (None, config), strict=True):
        stages.prepare(digest_dir=dataset, out=folder, config=settings, ms2_model="prosit-2020-hcd")
    records = [stages._read(folder, "prepared") for folder in folders]
    assert records[0]["selection"] == records[1]["selection"]
    assert records[1]["plan"]["settings"]["instrument"]["name"] == "timsTOF"
