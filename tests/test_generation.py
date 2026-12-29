from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

from peptide_predictors import ce, generation
from peptide_predictors.library import Digestion, export, library
from peptide_predictors.spectral import Spectra

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock


def test_shared_spectra(synthetic: Path, tmp_path: Path, julia: MagicMock) -> None:
    saved = tmp_path / "saved"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="parquet",
        prepare_for=["mumdia", "pioneer"],
        out_lib=saved,
    )
    data = Spectra.read(saved)
    assert data.meta["collision_energy"]["kind"] == "native"
    assert set(data.ions["role"]) == {"target", "mumdia", "pioneer"}
    assert data.meta["targets"] == 3
    out = tmp_path / "paired"
    export(lib=saved, format="mumdia", out_lib=out, nce=27)
    assert (
        pl.read_parquet(out / "lib_precursors.parquet")["label"].to_list()
        == ["target", "decoy"] * 3
    )
    pioneer = tmp_path / "library.poin"
    export(lib=saved, format="pioneer", out_lib=pioneer)
    assert json.loads((pioneer / "manifest.json").read_text())["pioneer"]["checked_nce"] == [
        23.0,
        30.0,
        35.0,
    ]
    assert julia.call_count == 2
    diann = tmp_path / "test.speclib.parquet"
    export(lib=saved, format="diann", out_lib=diann, top_n=5)
    frame = pl.read_parquet(diann)
    assert frame["Flags"].to_list() == [17, 1, 1, 1, 1] * 3
    assert frame["Decoy"].sum() == 0
    assert frame["Source.Id"].unique().to_list() == [""]


def test_calibration_and_fixed_energy(synthetic: Path, tmp_path: Path) -> None:
    reference = tmp_path / "rt.parquet"
    pl.DataFrame({"peptidoform": ["PEPTIDEK", "LEPTIDEK"], "rt_minutes": [2.0, 4.0]}).write_parquet(
        reference
    )
    config = tmp_path / "settings.json"
    config.write_text(
        json.dumps(
            {
                "predictors": {
                    "rt": {"model": "deeplc", "calibration": str(reference)},
                    "ms2": {"model": "prosit-2020-hcd"},
                    "im": None,
                },
                "collision_energy": {"mode": "fixed"},
            }
        )
    )
    out = tmp_path / "direct.parquet"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="diann",
        out_lib=out,
        config=config,
        nce=30,
    )
    assert pl.read_parquet(out)["IM"].max() == 0
    stored = tmp_path / "direct.parquet.library"
    assert Spectra.read(stored).meta["calibration_sha256"]
    with pytest.raises(ValueError, match="only at NCE"):
        export(lib=stored, format="diann", out_lib=tmp_path / "wrong.parquet", nce=31)
    with pytest.raises(ValueError, match="missing mumdia"):
        export(lib=stored, format="mumdia", out_lib=tmp_path / "missing")
    with pytest.raises(ValueError, match="outside"):
        export(lib=stored, format="diann", out_lib=stored / "test.parquet")
    manifest = stored / "manifest.json"
    info = json.loads(manifest.read_text())
    info["collision_energy"]["nce"] = 10
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="fixed spectrum"):
        Spectra.read(stored)
    del info["models"]
    manifest.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="invalid spectral library"):
        export(lib=stored, format="diann", out_lib=tmp_path / "broken.parquet")


def test_fixed_energy_model_rejects_nce(synthetic: Path, tmp_path: Path) -> None:
    out = tmp_path / "fixed"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="parquet",
        out_lib=out,
        ms2_model="ms2pip-hcd2021",
    )
    with pytest.raises(ValueError, match="Omit --nce"):
        export(lib=out, format="diann", out_lib=tmp_path / "wrong.parquet", nce=31)
    export(lib=out, format="diann", out_lib=tmp_path / "native.parquet")


def test_saved_fitted_grid(synthetic: Path, tmp_path: Path, workers: list[int]) -> None:
    out = tmp_path / "saved"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="parquet",
        out_lib=out,
        ms2_model="prosit-2020-hcd",
    )
    assert workers == [0, 1, 2, 3]
    export(lib=out, format="diann", out_lib=tmp_path / "fit.parquet", nce=32)
    manifest = out / "manifest.json"
    corruptions: list[tuple[dict[str, Any], str]] = [
        ({"precursors": 0}, "row counts"),
        ({"collision_energy": {"kind": "native"}}, "model or energy"),
        ({"collision_energy": {"kind": "fitted", "grid": []}}, "energy grid"),
    ]
    for change, msg in corruptions:
        data = json.loads(manifest.read_text())
        manifest.write_text(json.dumps({**data, **change}))
        with pytest.raises(ValueError, match=msg):
            Spectra.read(out)
        manifest.write_text(json.dumps(data))


def test_inconsistent_knots(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import numpy as np

    monkeypatch.setattr(generation, "NATIVE_KNOTS", np.arange(8))
    with pytest.raises(ValueError, match="shared native"):
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            format="parquet",
            out_lib=tmp_path / "saved",
        )


def test_batched_runtime(tmp_path: Path) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace
    from unittest.mock import Mock

    frame = pl.DataFrame({"id": [0, 1, 2], "peptidoform": ["PEPTIDEK", "AA", "PEPK"]})
    model = SimpleNamespace(
        fields=(), open=Mock(return_value=nullcontext()), validate=Mock(), predict=Mock()
    )
    outputs = list(ce.batches(frame, model, 2, tmp_path, "always", 1))
    assert len(outputs) == 2
    model.open.assert_called_once_with(tmp_path)
    assert [call.args[3].to_pylist() for call in model.predict.call_args_list] == [[1, 2], [0]]
