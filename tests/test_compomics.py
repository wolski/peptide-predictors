# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import csv
import gzip
import os
import sys
from importlib import metadata
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peptide_predictors import predict_im, predict_rt
from peptide_predictors.cli import main

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from unittest.mock import MagicMock


def examples() -> pa.Table:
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
def test_bad_im_input(field: str, value: object) -> None:
    row = examples().to_pylist()[0]
    row[field] = value
    with pytest.raises(ValueError, match="id=97"):
        predict_im(pa.Table.from_pylist([row]))


def test_bad_calibration() -> None:
    with pytest.raises(ValueError, match="rt_minutes"):
        predict_rt(examples(), model="deeplc", calibration=examples())
    with pytest.raises(ValueError, match="only for deeplc"):
        predict_rt(examples(), calibration=examples())


integration = pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")


@pytest.mark.models
@integration
def test_deeplc_raw() -> None:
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
def test_calibration() -> None:
    import deeplc
    from psm_utils import PSM, PSMList

    src = metadata.distribution("deeplc").locate_file(
        "deeplc/package_data/examples/example_psms.tsv.gz"
    )
    refs: dict[str, float] = {}
    with gzip.open(str(src), "rt") as stream:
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
def test_im2deep_and_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    mz = np.asarray(table["precursor_mz"], dtype=np.float64)
    charge = np.asarray(table["charge"], dtype=np.int64)
    recovered = im2deep.im2ccs(np.asarray(result["predicted_im"], dtype=np.float64), mz, charge)
    np.testing.assert_allclose(recovered, result["ccs"], rtol=1e-6)


def test_calibration_inputs() -> None:
    from peptide_predictors.compomics import DeepLC

    for rt in ([0.0, -1.0], [1.0, 1.0]):
        with pytest.raises(ValueError, match="calibration"):
            DeepLC(pa.table({"rt_minutes": rt, "peptidoform": ["AAVK", "PEPK"]}))


def test_optional_compomics_runtimes(
    modules: Callable[..., MagicMock], row: dict[str, Any], tmp_path: Path
) -> None:
    from peptide_predictors.compomics import DeepLC, IM2Deep
    from peptide_predictors.core import Peptide

    dl = modules("deeplc")
    modules("psm_utils")
    dl.predict.return_value = [1.5]
    dl.predict_and_calibrate.return_value = [7.0]
    calibration = pa.table({"peptidoform": ["PEPTIDE", "AAK"], "rt_minutes": [6.0, 3.0]})
    args = ([Peptide.parse(row["peptidoform"])], [row], pa.array([17]))
    for ref, value in [(None, 1.5), (calibration, 7.0)]:
        rt = DeepLC(ref)
        with rt.open(tmp_path) as infer:
            assert rt.predict(infer, *args)["rt"][0].as_py() == value
        with pytest.raises(ValueError, match="invalid DeepLC"):
            rt.predict(Mock(return_value=[]), *args)
    dl.calibrate.assert_called_once()
    im = modules("im2deep")
    predict = im.core._model_ops._predict_loop.return_value.numpy
    model = IM2Deep()
    with model.open(tmp_path) as infer:
        predict.return_value = [0.0]
        with pytest.raises(ValueError, match="CCS"):
            model.predict(infer, *args)
        predict.return_value = [155.0]
        im.ccs2im.return_value = [np.nan]
        with pytest.raises(ValueError, match="inverse mobility"):
            model.predict(infer, *args)
        im.ccs2im.return_value = [0.75]
        assert model.predict(infer, *args)["ccs"][0].as_py() == 155
    im.core._model_ops._get_architecture.return_value.load_from_checkpoint.assert_called_once()
