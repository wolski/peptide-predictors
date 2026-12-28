# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Integration against pinned public inputs. Run with PEPTIDE_MODELS set."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest
from ion_masses import ion_masses

from peptide_predictors import predict_ms2, predict_rt, predict_splines

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import MagicMock

    from numpy.typing import NDArray

# Only the public-reference tests below require external weights.
data = np.load(Path(__file__).with_name("reference.npz"), allow_pickle=False)


@pytest.fixture(scope="module")
def models() -> Path:
    if "PEPTIDE_MODELS" not in os.environ:
        pytest.skip("set PEPTIDE_MODELS to the local model pack")
    return Path(os.environ["PEPTIDE_MODELS"])


def inputs(seq: Any, **columns: Any) -> pa.Table:
    return pa.table({"id": [f"p{i}" for i in range(len(seq))], "peptidoform": seq, **columns})


@pytest.mark.models
def test_rt(models: Path) -> None:
    table = inputs(data["rt_peptide_sequences"])
    output = predict_rt(table, model_dir=models, batch_size=3)
    assert output["id"].equals(table["id"])
    assert output.schema.metadata[b"scale"] == b"%ACN"
    np.testing.assert_allclose(output["rt"], data["rt_rt"], atol=1e-5, rtol=0)


@pytest.mark.models
def test_altimeter(models: Path) -> None:
    table = inputs(
        [
            "AAAAAA",
            "PEPTIPEPTIPEPTIPEPTIPEPTIPEPT",
            "RHKDESTNQC[UNIMOD:4]GPAVILMFYW",
            "RHKDESTNQC[UNIMOD:4]GPAVILM[UNIMOD:35]FYW",
        ],
        charge=[3] * 4,
        nce=[17.0, 23.0, 27.0, 35.0],
    )
    result = predict_splines(table, model_dir=models)
    valid = data["alt_index"] >= 0
    assert len(result) == 457
    np.testing.assert_array_equal(result["fragment_index"], data["alt_index"][valid])
    # Keep the original array immutable. Verify all changed masses independently
    # and show that cumulative, rather than per-ion, deltas explain the fixture.
    published = data["alt_mz"][valid]
    expected = published.copy()
    formulas = ion_masses()
    for i, label in enumerate(result["annotation"].to_pylist()):
        assert isinstance(label, str)
        if label.startswith("I"):
            individual, cumulative = formulas[label]
            assert published[i] == np.float32(cumulative), label
            expected[i] = individual
    assert np.count_nonzero(expected != published) == 51
    np.testing.assert_array_equal(result["mz"], expected)
    coefs = data["alt_coefs"].transpose(0, 2, 1)[valid]
    np.testing.assert_allclose(
        np.array(result["coefficients"].to_pylist()), coefs, atol=1e-5, rtol=0
    )
    np.testing.assert_array_equal(result["knots"][0].as_py(), data["alt_knots"])
    fixed = predict_ms2(table, model="altimeter", model_dir=models, batch_size=2)
    assert fixed["id"].equals(result["id"])
    assert fixed["annotation"].equals(result["annotation"])
    pioneer = np.loadtxt(Path(__file__).with_name("pioneer_basis.csv"), delimiter=",")
    expected = (coefs * pioneer[1:5, 1:][np.nonzero(valid)[0]]).sum(axis=1).clip(min=0)
    np.testing.assert_allclose(fixed["intensity"], expected, atol=1e-5, rtol=0)


@pytest.mark.models
def test_unispec(models: Path) -> None:
    import torch

    table = inputs(
        data["uni_peptide_sequences"].ravel(),
        charge=data["uni_precursor_charges"].ravel(),
        nce=data["uni_collision_energies"].ravel(),
        instrument=data["uni_instrument_types"].ravel(),
    )
    original_backend = torch.backends.mkldnn.enabled
    result = predict_ms2(table, model="unispec", model_dir=models)
    assert torch.backends.mkldnn.enabled == original_backend
    valid = data["uni_intensities"] >= 0
    assert len(result) == 9915
    np.testing.assert_array_equal(result["annotation"], data["uni_annotation"][valid])
    np.testing.assert_array_equal(result["mz"], data["uni_mz"][valid])
    np.testing.assert_allclose(
        result["intensity"], data["uni_intensities"][valid], rtol=0, atol=1e-6
    )


@pytest.mark.models
def test_unispec_intact_projection(models: Path) -> None:
    import pyarrow.compute as pc

    from peptide_predictors import core
    from peptide_predictors.torch_models import UniSpec

    source = inputs(
        ["PEPTIDE", "AAAAC[UNIMOD:4]LDK"], charge=[2, 3], nce=[21, 39], instrument=["Lumos"] * 2
    )
    adapter = UniSpec()
    adapter.peak_limit = None
    full = core.run(source, adapter, models, 2)
    expected = full.filter(pc.match_substring_regex(full["annotation"], r"^[by]\d+(?:\^\d+)?$"))
    adapter.intact_by = True
    assert core.run(source, adapter, models, 2).equals(expected)


@pytest.mark.models
def test_prosit_hcd(models: Path) -> None:
    # Skip the two Koina examples with unmodified C, outside the supported profile.
    table = inputs(
        ["AA", "PEPTIPEPTIPEPTIPEPTIPEPTIPEPT", "RHKDESTNQC[UNIMOD:4]GPAVILMFYW"],
        charge=[3] * 3,
        nce=[25] * 3,
    )
    result = predict_ms2(table, model="prosit-2020-hcd", model_dir=models)
    expected = data["hcd_int"][[0, 1, 3]]
    np.testing.assert_allclose(result["intensity"], expected[expected >= 0], rtol=0, atol=1e-5)
    assert result["annotation"][0].as_py() == "y1+1"
    assert result["mz"][0].as_py() == pytest.approx(90.05495, abs=1e-5)


@pytest.mark.models
def test_prosit_timstof(models: Path) -> None:
    table = inputs(
        data["tof_seq"].ravel(), charge=data["tof_charge"].ravel(), nce=data["tof_ce"].ravel()
    )
    result = predict_ms2(table, model="prosit-2023-timstof", model_dir=models)
    expected = data["tof_int"]
    np.testing.assert_allclose(result["intensity"], expected[expected >= 0], rtol=0, atol=1e-5)
    assert len(set(result["id"].to_pylist())) == 1000


@pytest.mark.models
def test_parquet_cli(models: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import pyarrow.parquet as pq

    from peptide_predictors.cli import main

    src = tmp_path / "peptides.parquet"
    dest = tmp_path / "result.parquet"
    table = pa.table(
        {
            "id": pa.array([75, 10], type=pa.uint32()),
            "peptidoform": data["rt_peptide_sequences"][:2],
        }
    )
    pq.write_table(table, src)
    monkeypatch.setattr(
        sys, "argv", ["peptide-predictors", "rt", str(src), str(dest), "--model-dir", str(models)]
    )
    main()
    out = pq.read_table(dest)
    assert out["id"].equals(table["id"])
    assert out.schema.metadata[b"model"] == b"chronologer"
    np.testing.assert_allclose(out["rt"], data["rt_rt"][:2], atol=1e-5, rtol=0)
    with pytest.raises(SystemExit, match="2"):
        main()
    assert pq.read_table(dest).equals(out)


def test_torch_context(tmp_path: Path, modules: Callable[..., MagicMock]) -> None:
    from peptide_predictors.torch_models import TorchCPU

    torch = modules("torch")
    with TorchCPU.open(tmp_path) as infer:
        infer(np.ones((2, 3)))
    torch.jit.load.assert_called_once_with(str(tmp_path), map_location="cpu")
    torch.inference_mode.assert_called_once()


def test_chronologer_encoding() -> None:
    from unittest.mock import MagicMock

    from peptide_predictors.core import Peptide
    from peptide_predictors.torch_models import Chronologer

    model = Chronologer()
    with pytest.raises(ValueError, match="cyclization"):
        model.validate(Peptide.parse("AE[UNIMOD:27]K"), {})
    infer = MagicMock()
    infer.return_value.numpy.return_value = np.array([3.0, 4.0])
    peptides = [Peptide.parse(s) for s in ("E[UNIMOD:27]K", "C[UNIMOD:385]AA")]
    for p in peptides:
        model.validate(p, {})
    assert model.predict(infer, peptides, [{}, {}], pa.array([1, 2]))["rt"].to_pylist() == [
        3.0,
        4.0,
    ]
    assert infer.call_args.args[0][:, 0].tolist() == [40, 41]
    infer.return_value.numpy.return_value = np.array([np.nan])
    with pytest.raises(ValueError, match="non-finite"):
        model.predict(infer, peptides, [{}, {}], pa.array([1, 2]))


def test_unispec_backend_paths(
    modules: Callable[..., MagicMock], row: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import MagicMock

    from peptide_predictors import torch_models as tm
    from peptide_predictors.core import Peptide

    model = tm.UniSpec()
    torch = modules("torch")
    raw = np.ones((1, model.math.dicsz), dtype=np.float32)
    infer = MagicMock()
    infer.return_value.numpy.return_value = raw
    peptide = Peptide.parse(row["peptidoform"])
    model.peak_limit = None
    for arch in ("x86_64", "aarch64"):
        monkeypatch.setattr(tm.sys, "platform", "linux")
        monkeypatch.setattr(tm.platform, "machine", lambda arch=arch: arch)
        model.intact_by = arch == "aarch64"
        result = model.predict(infer, [peptide], [row], pa.array([1]))
        assert len(result) > 0
        if model.intact_by:
            assert all(
                isinstance(x, str) and x.startswith(("b", "y"))
                for x in result["annotation"].to_pylist()
            )
    torch.backends.mkldnn.flags.assert_called_once_with(enabled=False)
    raw.fill(0)
    with pytest.raises(ValueError, match="invalid UniSpec"):
        model.predict(infer, [peptide], [row], pa.array([1]))


def test_altimeter_output_shapes(row: dict[str, Any]) -> None:
    from unittest.mock import MagicMock

    from peptide_predictors.core import Peptide
    from peptide_predictors.energy import NATIVE_KNOTS
    from peptide_predictors.torch_models import Altimeter, AltimeterSplines

    model = Altimeter()
    model.peak_limit = None
    peptide = Peptide.parse(row["peptidoform"])
    size = model.ions.dicsz
    coef = np.ones((1, 4, size))
    tensors = [MagicMock() for _ in range(3)]
    for tensor, value in zip(
        tensors, [coef, NATIVE_KNOTS[None, :], np.ones((1, size))], strict=True
    ):
        tensor.numpy.return_value = value
    infer = MagicMock(return_value=tensors)
    args = (infer, [peptide], [row], pa.array([17]))
    curves = AltimeterSplines().predict(*args)
    assert len(curves) > 0
    assert curves["coefficients"][0].as_py() == [1.0] * 4
    assert "knots" not in model.predict(*args).column_names
    model.retain_splines = True
    peaks = model.predict(*args)
    assert "knots" in peaks.column_names
    assert np.all(np.asarray(peaks["mz"]) > 0)
    coef[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite Altimeter"):
        model.predict(*args)


def test_duplicate_knots() -> None:
    from peptide_predictors.torch_models import cubic_basis

    with pytest.raises(ValueError, match="strictly increasing"):
        cubic_basis(np.ones((1, 8)), np.ones(1))


@pytest.mark.parametrize("intact", [False, True])
def test_unispec_shared_grid_matches_independent_energies(
    intact: bool, modules: Callable[..., MagicMock]
) -> None:
    from unittest.mock import MagicMock, patch

    from peptide_predictors import core
    from peptide_predictors.config import DEFAULT_GRID, CollisionEnergy
    from peptide_predictors.energy import EnergyPredictor, fitter
    from peptide_predictors.torch_models import UniSpec

    modules("torch")
    source = inputs(
        ["PEPTIDEK", "AC[UNIMOD:4]M[UNIMOD:35]PK", "M[UNIMOD:35]PAC[UNIMOD:4]K", "GG"],
        charge=[2, 3, 2, 1],
        instrument=["QE", "Lumos", "Elite", "Lumos"],
        nce=[25.0, 35.0, 25.0, 30.0],
    )
    model = UniSpec()
    model.intact_by = intact
    grid = DEFAULT_GRID if intact else tuple(float(e) for e in range(20, 42, 3))
    energy = EnergyPredictor(model, CollisionEnergy(mode="spline", grid=list(grid)))
    rows, peptides = core.validate(source, energy, 128)
    ids = source["id"]
    # Changing rankings, genuine zeros and a base peak outside the retained set.
    signals = np.random.default_rng(4).random(
        (len(grid), len(source), model.math.dicsz), dtype=np.float32
    )
    signals[:, :, model.math.dictionary["y1"]] = 0
    signals[:, :, model.math.dictionary["a1"]] = 2
    features: list[NDArray[np.float32]] = []

    def infer(x: NDArray[np.float32]) -> MagicMock:
        result = MagicMock()
        result.numpy.return_value = signals[len(features)]
        features.append(x.copy())
        return result

    independent = [
        model.predict(infer, peptides, [dict(r, nce=nce) for r in rows], ids) for nce in grid
    ]
    expected_features = np.stack(features)
    features.clear()
    expected = np.column_stack(
        [np.array(t["intensity"].to_pylist(), dtype=np.float32) for t in independent]
    )
    with patch.object(model.math, "grid_layout", wraps=model.math.grid_layout) as layout:
        first, observed = model.sample_grid(infer, peptides, rows, ids, grid)
        layout.assert_called_once()
    np.testing.assert_array_equal(expected_features, np.stack(features))
    np.testing.assert_array_equal(observed, expected)
    assert first.select(["id", "annotation", "mz", "instrument"]).equals(
        independent[0].select(["id", "annotation", "mz", "instrument"])
    )
    features.clear()
    result = energy.predict(infer, peptides, rows, ids)
    np.testing.assert_array_equal(
        np.array(result["coefficients"].to_pylist(), dtype=np.float32),
        fitter(grid).fit(expected),
    )
    # A new batch sharing structural masks still needs its own masses and validation.
    features.clear()
    signals[-1, 0, 0] = np.nan
    with pytest.raises(ValueError, match="invalid UniSpec"):
        energy.predict(infer, peptides, rows, ids)
