"""Compare AlphaPeptDeep predictions to the pinned fork on mixed peptide lengths."""

import os

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_im, predict_ms2, predict_rt
from peptide_predictors.registry import verify

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS"),
]


def precursors():
    return pa.table(
        dict(
            id=[97, 18, 20],
            peptidoform=["WGDIEFPPPFGR", "PEPTIDEK", "PES[UNIMOD:21]STIDEK"],
            charge=[2, 2, 3],
            nce=[27, 30, 30],
            instrument=["Lumos"] * 3,
            precursor_mz=[709.3485942, 464.73474, 362.4847935],
        )
    )


def native(kind, cls):
    import pandas as pd

    frame = pd.DataFrame(
        dict(
            sequence=["WGDIEFPPPFGR", "PEPTIDEK", "PESSTIDEK"],
            mods=["", "", "Phospho@S"],
            mod_sites=["", "", "3"],
            charge=[2, 2, 3],
            nce=[27, 30, 30],
            instrument=["Lumos"] * 3,
            precursor_mz=[709.3485942, 464.73474, 362.4847935],
            nAA=[12, 8, 9],
        )
    )
    model = cls(device="cpu")
    path, _ = verify("alphapeptdeep")
    model.load(str(path), model_path_in_zip=f"generic/{kind}.pth")
    if kind == "ms2":
        separate = [
            model.predict(frame.iloc[[i]].copy().reset_index(drop=True)) for i in range(len(frame))
        ]
        mixed = model.predict(frame.copy())
        np.testing.assert_allclose(mixed, pd.concat(separate), atol=1e-6, rtol=1e-5)
        return frame, separate
    result = model.predict(frame)
    return frame, result


def test_alpha_rt():
    from peptdeep.model.rt import AlphaRTModel

    _, df = native("rt", AlphaRTModel)
    data = precursors()
    out = predict_rt(data, model="alphapeptdeep", batch_size=2)
    assert out["id"].equals(data["id"])
    np.testing.assert_allclose(out["rt"], df.rt_pred, atol=1e-5)


def test_alpha_im():
    from peptdeep.model.ccs import AlphaCCSModel, ccs_to_mobility_pred_df

    _, df = native("ccs", AlphaCCSModel)
    expected = ccs_to_mobility_pred_df(df)
    out = predict_im(precursors(), model="alphapeptdeep", batch_size=2)
    assert out["id"].equals(precursors()["id"])
    np.testing.assert_allclose(out["ccs"], expected.ccs_pred, rtol=1e-6)
    np.testing.assert_allclose(out["predicted_im"], expected.mobility_pred, rtol=1e-6)


def test_alpha_ms2():
    from peptdeep.model.ms2 import pDeepModel

    data = precursors()
    _, peaks = native("ms2", pDeepModel)
    out = predict_ms2(data, model="alphapeptdeep", batch_size=2)
    expected = []
    for frag, key in zip(peaks, [97, 18, 20], strict=True):
        for ion in "by":
            for z in [1, 2]:
                y = frag[f"{ion}_z{z}"].to_numpy()
                expected.extend(
                    (key, f"{ion}{i}+{z}", x) for i, x in enumerate(y if ion == "b" else y[::-1], 1)
                )
    keys, labels, intensities = zip(*expected, strict=True)
    assert out["id"].to_pylist() == list(keys)
    assert out["annotation"].to_pylist() == list(labels)
    np.testing.assert_allclose(out["intensity"], intensities, atol=1e-6)
    assert np.max(out["intensity"].to_numpy()) > 0
    ion = next(r for r in out.to_pylist() if r["id"] == 18 and r["annotation"] == "y1+1")
    assert ion["mz"] == pytest.approx(147.1128, abs=1e-4)
