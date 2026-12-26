from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_ms2
from peptide_predictors.registry import verify

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from unittest.mock import MagicMock


@pytest.mark.models
@pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")
def test_hcd2021() -> None:
    from ms2pip import predict_batch
    from psm_utils import PSM, PSMList

    seqs = ["PEPTIDEK", "WGDIEFPPPFGR", "PEPM[UNIMOD:35]TIDEK"]
    data = pa.table({"id": ["j", "i", "h"], "peptidoform": seqs, "charge": [2] * 3})
    out = predict_ms2(data, model="ms2pip-hcd2021", batch_size=2)
    assert out["nce"].null_count == len(out)
    assert out["id"].to_pylist() == ["j"] * 14 + ["i"] * 22 + ["h"] * 16
    path, _ = verify("ms2pip-hcd2021")
    psms = PSMList(
        psm_list=[PSM(peptidoform=f"{seq}/2", spectrum_id=str(i)) for i, seq in enumerate(seqs)]
    )
    results = predict_batch(psms, model="HCD2021", model_dir=path, processes=1)
    for key, result in zip(["j", "i", "h"], results, strict=True):
        for ion in "by":
            ions = [
                r for r in out.to_pylist() if r["id"] == key and r["annotation"].startswith(ion)
            ]
            assert [r["annotation"] for r in ions] == [f"{ion}{i + 1}+1" for i in range(len(ions))]
            np.testing.assert_allclose(
                [r["intensity"] for r in ions],
                np.maximum(0, 2.0 ** result.predicted_intensity[ion] - 0.001),
                atol=1e-7,
            )
            np.testing.assert_array_equal([r["mz"] for r in ions], result.theoretical_mz[ion])
    assert out["mz"][7].as_py() == pytest.approx(147.1128, abs=1e-4)


def test_xgboost_protocol(
    modules: Callable[..., MagicMock],
    tmp_path: Path,
    row: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from contextlib import nullcontext

    from peptide_predictors import ms2pip
    from peptide_predictors.core import Peptide
    from peptide_predictors.ms2pip import MS2PIP

    model = MS2PIP()
    with pytest.raises(ValueError, match="4 residues"):
        model.validate(Peptide.parse("AA"), row)
    monkeypatch.setattr(ms2pip, "isolated", Mock(return_value=nullcontext(tmp_path)))
    with model.open(tmp_path) as path:
        assert path == tmp_path
    xgb = modules("ms2pip._utils.xgb_models")
    modules("ms2pip.constants", MODELS={"HCD2021": {"fragmentation": "HCD"}})
    modules("ms2pip.core", NUM_FEATURES=2)
    lib = modules("ms2rescore_rs")
    lib.ms2pip_compute_features.return_value = [np.ones((3, 2))]
    mz = {"b": np.arange(1.0, 4.0), "y": np.arange(10.0, 13.0)}
    lib.ms2pip_compute_theoretical_mz.return_value = [mz]
    xgb.predict_intensities.return_value = [{"b": np.zeros(3), "y": np.ones(3)}]
    args = ([Peptide.parse("AM[UNIMOD:35]AK")], [row], pa.array([17]))
    with model.network(tmp_path) as infer:
        result = model.predict(infer, *args)
        assert len(result) == 6
        assert result["nce"].null_count == 6
        assert result["intensity"][0].as_py() == pytest.approx(0.999)
        mz["b"][0] = np.nan
        with pytest.raises(ValueError, match="invalid MS"):
            model.predict(infer, *args)
        mz["b"] = np.ones(2)
        with pytest.raises(ValueError, match="ion count"):
            model.predict(infer, *args)
