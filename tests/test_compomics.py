import csv
import gzip
import os
import sys
from importlib import metadata

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peptide_predictors import predict_im, predict_rt
from peptide_predictors.cli import main


def examples():
    # Short public example peptides, including oxidation and carbamidomethylation.
    return pa.table(
        {
            "id": pa.array([97, 3, 10], type=pa.uint32()),
            "peptidoform": [
                "WGDIEFPPPFGR",
                "INPDGSQSVVEVPYAR",
                "RHKDESTNQC[UNIMOD:4]GPAVILM[UNIMOD:35]FYW",
            ],
            "charge": [2, 2, 3],
            "precursor_mz": [709.3485942, 865.939033, 823.3877051],
        }
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("charge", 7),
        ("charge", 0),
        ("precursor_mz", None),
        ("precursor_mz", np.nan),
        ("precursor_mz", -1),
        ("peptidoform", "A" * 61),
        ("peptidoform", "PEP[UNIMOD:999]"),
    ],
)
def test_bad_im_input(field, value):
    row = examples().to_pylist()[0]
    row[field] = value
    with pytest.raises(ValueError, match="id=97"):
        predict_im(pa.Table.from_pylist([row]))


def test_bad_calibration():
    with pytest.raises(ValueError, match="rt_minutes"):
        predict_rt(examples(), model="deeplc", calibration=examples())
    with pytest.raises(ValueError, match="only for deeplc"):
        predict_rt(examples(), calibration=examples())


integration = pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")


@pytest.mark.models
@integration
def test_deeplc_raw():
    import deeplc

    table = examples()
    expected = deeplc.predict(table["peptidoform"].to_pylist(), predict_kwargs={"device": "cpu"})
    result = predict_rt(table, model="deeplc", batch_size=2)
    assert result["id"].equals(table["id"])
    assert result.schema.metadata[b"model_version"] == b"4.5.1"
    assert result.schema.metadata[b"scale"] == b"DeepLC uncalibrated"
    np.testing.assert_allclose(result["rt"], expected, rtol=1e-5, atol=1e-5)


@pytest.mark.models
@integration
def test_calibration():
    import deeplc
    from psm_utils import PSM, PSMList

    src = metadata.distribution("deeplc").locate_file(
        "deeplc/package_data/examples/example_psms.tsv.gz"
    )
    refs = {}
    with gzip.open(src, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            seq = row["peptidoform"].split("/")[0]
            if set(seq) <= set("ACDEFGHIKLMNPQRSTVWY") and 6 <= len(seq) <= 40:
                refs[seq] = float(row["retention_time"])
            if len(refs) == 64:
                break
    ref = pa.table({"peptidoform": list(refs), "rt_minutes": list(refs.values())})
    psms = PSMList(
        psm_list=[
            PSM(peptidoform=p, retention_time=t, spectrum_id=str(i))
            for i, (p, t) in enumerate(refs.items())
        ]
    )
    table = examples()
    native = deeplc.predict_and_calibrate(
        table["peptidoform"].to_pylist(), psm_list_reference=psms, predict_kwargs={"device": "cpu"}
    )
    out = predict_rt(table, model="deeplc", calibration=ref)
    assert out.schema.metadata[b"scale"] == b"minutes"
    np.testing.assert_allclose(out["rt"], native, atol=1e-4, rtol=1e-5)


@pytest.mark.models
@integration
def test_im2deep_and_cli(tmp_path, monkeypatch):
    import im2deep
    from psm_utils import PSM, PSMList

    table = examples()
    psms = PSMList(
        psm_list=[
            PSM(peptidoform=f"{r['peptidoform']}/{r['charge']}", spectrum_id=str(i))
            for i, r in enumerate(table.to_pylist())
        ]
    )
    native = im2deep.predict(psms, predict_kwargs={"device": "cpu"})
    src = tmp_path / "input.parquet"
    dest = tmp_path / "output.parquet"
    pq.write_table(table, src)
    monkeypatch.setattr(
        sys, "argv", ["peptide-predictors", "im", str(src), str(dest), "--batch-size", "2"]
    )
    main()
    result = pq.read_table(dest)
    assert result["id"].equals(table["id"])
    assert result.schema.metadata[b"model_version"] == b"2.0.2"
    assert result.schema.metadata[b"mobility"] == b"1/K0"
    np.testing.assert_allclose(result["ccs"], native, rtol=1e-5)
    mz = table["precursor_mz"].to_numpy()
    charge = table["charge"].to_numpy()
    recovered = im2deep.im2ccs(result["predicted_im"].to_numpy(), mz, charge)
    np.testing.assert_allclose(recovered, result["ccs"], rtol=1e-6)
