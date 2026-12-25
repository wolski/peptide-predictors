"""Integration against pinned public inputs. Run with PEPTIDE_MODELS set."""

import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
from ion_masses import ion_masses

from peptide_predictors import predict_ms2, predict_rt, predict_splines

pytestmark = pytest.mark.models
data = np.load(Path(__file__).with_name("reference.npz"), allow_pickle=False)


@pytest.fixture(scope="module")
def models():
    if "PEPTIDE_MODELS" not in os.environ:
        pytest.skip("set PEPTIDE_MODELS to the local model pack")
    return Path(os.environ["PEPTIDE_MODELS"])


def inputs(seq, **columns):
    return pa.table({"id": [f"p{i}" for i in range(len(seq))], "peptidoform": seq, **columns})


def test_rt(models):
    table = inputs(data["rt_peptide_sequences"])
    output = predict_rt(table, model_dir=models, batch_size=3)
    assert output["id"].equals(table["id"])
    assert output.schema.metadata[b"scale"] == b"%ACN"
    np.testing.assert_allclose(output["rt"], data["rt_rt"], atol=1e-5, rtol=0)


def test_altimeter(models):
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
        if label.startswith("I"):
            individual, cumulative = formulas[label]
            assert published[i] == np.float32(cumulative), label
            expected[i] = individual
    assert np.count_nonzero(expected != published) == 51
    np.testing.assert_array_equal(result["mz"], expected)
    coefs = data["alt_coefs"].transpose(0, 2, 1)[valid]
    np.testing.assert_allclose(result["coefficients"].to_pylist(), coefs, atol=1e-5, rtol=0)
    np.testing.assert_array_equal(result["knots"][0].as_py(), data["alt_knots"])
    fixed = predict_ms2(table, model="altimeter", model_dir=models, batch_size=2)
    assert fixed["id"].equals(result["id"])
    assert fixed["annotation"].equals(result["annotation"])
    pioneer = np.loadtxt(Path(__file__).with_name("pioneer_basis.csv"), delimiter=",")
    expected = (coefs * pioneer[1:5, 1:][np.nonzero(valid)[0]]).sum(axis=1).clip(min=0)
    np.testing.assert_allclose(fixed["intensity"], expected, atol=1e-5, rtol=0)


def test_unispec(models):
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


def test_unispec_intact_projection(models):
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


def test_prosit_hcd(models):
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


def test_prosit_timstof(models):
    table = inputs(
        data["tof_seq"].ravel(), charge=data["tof_charge"].ravel(), nce=data["tof_ce"].ravel()
    )
    result = predict_ms2(table, model="prosit-2023-timstof", model_dir=models)
    expected = data["tof_int"]
    np.testing.assert_allclose(result["intensity"], expected[expected >= 0], rtol=0, atol=1e-5)
    assert len(set(result["id"].to_pylist())) == 1000


def test_parquet_cli(models, tmp_path, monkeypatch):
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
