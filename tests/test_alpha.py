"""Compare AlphaPeptDeep predictions to the pinned fork on mixed peptide lengths."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_im, predict_ms2, predict_rt
from peptide_predictors.registry import verify

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from unittest.mock import MagicMock


def precursors() -> pa.Table:
    return pa.table(
        {
            "id": [97, 18, 20],
            "peptidoform": ["WGDIEFPPPFGR", "PEPTIDEK", "PES[UNIMOD:21]STIDEK"],
            "charge": [2, 2, 3],
            "nce": [27, 30, 30],
            "instrument": ["Lumos"] * 3,
            "precursor_mz": [709.3485942, 464.73474, 362.4847935],
        }
    )


def native(kind: str, cls: Any) -> Any:
    import pandas as pd

    frame = pd.DataFrame(
        {
            "sequence": ["WGDIEFPPPFGR", "PEPTIDEK", "PESSTIDEK"],
            "mods": ["", "", "Phospho@S"],
            "mod_sites": ["", "", "3"],
            "charge": [2, 2, 3],
            "nce": [27, 30, 30],
            "instrument": ["Lumos"] * 3,
            "precursor_mz": [709.3485942, 464.73474, 362.4847935],
            "nAA": [12, 8, 9],
        }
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


@pytest.mark.models
@pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")
def test_alpha_rt() -> None:
    from peptdeep.model.rt import AlphaRTModel

    _, df = native("rt", AlphaRTModel)
    data = precursors()
    out = predict_rt(data, model="alphapeptdeep", batch_size=2)
    assert out["id"].equals(data["id"])
    np.testing.assert_allclose(out["rt"], df.rt_pred, atol=1e-5)


@pytest.mark.models
@pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")
def test_alpha_im() -> None:
    from peptdeep.model.ccs import AlphaCCSModel, ccs_to_mobility_pred_df

    _, df = native("ccs", AlphaCCSModel)
    expected = ccs_to_mobility_pred_df(df)
    out = predict_im(precursors(), model="alphapeptdeep", batch_size=2)
    assert out["id"].equals(precursors()["id"])
    np.testing.assert_allclose(out["ccs"], expected.ccs_pred, rtol=1e-6)
    np.testing.assert_allclose(out["predicted_im"], expected.mobility_pred, rtol=1e-6)


@pytest.mark.models
@pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")
def test_alpha_ms2() -> None:
    from peptdeep.model.ms2 import pDeepModel

    data = precursors()
    _, peaks = native("ms2", pDeepModel)
    out = predict_ms2(data, model="alphapeptdeep", batch_size=2)
    expected: list[tuple[int, str, float]] = []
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
    assert np.max(np.asarray(out["intensity"], dtype=np.float64)) > 0
    ion = next(r for r in out.to_pylist() if r["id"] == 18 and r["annotation"] == "y1+1")
    assert ion["mz"] == pytest.approx(147.1128, abs=1e-4)


def test_dataframe_and_native_boundaries(
    modules: Callable[..., MagicMock], row: dict[str, Any], tmp_path: Path
) -> None:
    from unittest.mock import MagicMock

    from peptide_predictors.alpha import AlphaIM, AlphaMS2, AlphaRT
    from peptide_predictors.core import Peptide

    ids = pa.array([17])
    data = MagicMock()
    ccs = modules("peptdeep.model.ccs")
    ccs.ccs_to_mobility_pred_df.return_value = data
    modules("peptdeep.model.rt")
    modules("peptdeep.model.ms2")
    peptide = Peptide.parse("[UNIMOD:1]-M[UNIMOD:35]AK")
    for model in (AlphaRT(), AlphaIM(), AlphaMS2()):
        with model.open(tmp_path) as call:
            assert callable(call)
    infer = MagicMock(return_value=data)
    args = (infer, [peptide], [row], ids)
    data.__getitem__.return_value.to_numpy.return_value = np.array([0.25])
    assert AlphaRT().predict(*args)["rt"][0].as_py() == 0.25
    assert infer.call_args.args[0].iloc[0]["mod_sites"] == "1;0"
    AlphaRT().predict(infer, [Peptide.parse("MAK")], [row], ids)
    data.__getitem__.return_value.to_numpy.return_value = np.array([np.nan])
    with pytest.raises(ValueError, match="invalid AlphaPeptDeep RT"):
        AlphaRT().predict(*args)
    data.__getitem__.return_value.to_numpy.return_value = np.array([[200.0, 0.75]])
    assert AlphaIM().predict(*args)["predicted_im"][0].as_py() == 0.75
    data.__getitem__.return_value.to_numpy.return_value = np.array([[200.0, 0.0]])
    with pytest.raises(ValueError, match="mobility"):
        AlphaIM().predict(*args)
    with pytest.raises(ValueError, match="instrument"):
        AlphaMS2().validate(peptide, {**row, "instrument": "other"})

    def predict_peaks(frame: Any) -> MagicMock:
        frame["frag_start_idx"] = 0
        frame["frag_stop_idx"] = 2
        return data

    infer.side_effect = predict_peaks
    values = data.iloc.__getitem__.return_value.__getitem__.return_value.to_numpy
    values.return_value = np.array([0.25, 0.5])
    peaks = AlphaMS2().predict(*args)
    assert peaks["intensity"].to_pylist() == [0.25, 0.5] * 2 + [0.5, 0.25] * 2
    values.return_value = np.zeros(2)
    with pytest.raises(ValueError, match="empty b/y"):
        AlphaMS2().predict(*args)
