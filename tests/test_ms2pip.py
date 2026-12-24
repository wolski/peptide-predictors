import os

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_ms2
from peptide_predictors.registry import verify


@pytest.mark.models
@pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")
def test_hcd2021():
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
