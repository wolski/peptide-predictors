import os
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_ms2, predict_rt
from peptide_predictors.core import Peptide
from peptide_predictors.ptm import PrositPTM

data = np.load(Path(__file__).with_name("ptm.npz"), allow_pickle=False)
integration = pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")


def example():
    return pa.table(
        {
            "id": [12, 6],
            "peptidoform": data["peptide_sequences"].ravel(),
            "charge": data["precursor_charges"].ravel(),
            "nce": data["collision_energies"].ravel(),
            "fragmentation": data["fragmentation_types"].ravel(),
        }
    )


def test_ptm_features():
    rows = example().to_pylist()
    feats = PrositPTM("prosit-2024-ptm").features(
        [Peptide.parse(r["peptidoform"]) for r in rows], rows
    )
    for key, arr in feats.items():
        np.testing.assert_array_equal(arr, data[key].reshape(arr.shape))


@pytest.mark.models
@integration
def test_ptm_2024_reference():
    out = predict_ms2(example(), model="prosit-2024-ptm")
    mask = data["intensities"] >= 0
    np.testing.assert_array_equal(out["annotation"], data["annotation"][mask])
    np.testing.assert_allclose(out["intensity"], data["intensities"][mask], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(
        out["mz"].to_numpy().astype("float32"), data["mz"][mask].astype("float32")
    )
    assert out["fragmentation"].to_pylist() == ["HCD"] * int(mask[0].sum()) + ["CID"] * int(
        mask[1].sum()
    )


@pytest.mark.models
@integration
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Shared 2024 and 22PTM iRT weights miss Koina's 1e-6 threshold on tested CPUs",
)
def test_ptm_irt_published_tolerance():
    out = predict_rt(example(), model="prosit-2024-ptm-irt")
    np.testing.assert_allclose(out["rt"], data["irt"].ravel(), atol=1e-6, rtol=0)


@pytest.mark.models
@integration
@pytest.mark.parametrize(
    "model", ["2024-ptm", "2025-40ptm", "2025-22ptm", "2025-ptm1", "2025-ptm2", "2025-lac"]
)
def test_ptm_pair_execution(model):
    table = example()
    if model.endswith(("ptm1", "lac", "ptm2")):
        modified = "PEPM[UNIMOD:35]TIDEK" if model.endswith("ptm2") else "PEPTIDEK[UNIMOD:2114]"
        table = table.set_column(1, "peptidoform", pa.array(["PEPTIDEK", modified])).append_column(
            "instrument", pa.array(["Lumos", "Astral"])
        )
    model = "prosit-" + model
    ms = predict_ms2(table, model=model)
    rt = predict_rt(table, model=model + "-irt")
    assert rt["id"].equals(table["id"]) and rt.schema.metadata[b"scale"] == b"iRT"
    assert np.isfinite(rt["rt"]).all() and np.ptp(rt["rt"].to_numpy()) > 0
    for key in [12, 6]:
        y = ms["intensity"].to_numpy()[ms["id"].to_numpy() == key]
        assert len(y) > 0 and np.max(y) == 1 and np.min(y) >= 0
    if model in ("prosit-2024-ptm", "prosit-2025-22ptm"):
        assert b"validation" in rt.schema.metadata
        assert np.max(np.abs(rt["rt"].to_numpy() - data["irt"].ravel())) < 0.0001


@pytest.mark.models
@integration
def test_metamorpheus_network():
    import torch

    from peptide_predictors.metamorpheus import MetaMorpheus, _network

    # Synthetic parameter recipe and outputs from mzLib's Predict_IsTheNetworks.
    t = pa.table(
        {
            "id": [1, 2, 3],
            "peptidoform": ["PEPTIDEK", "PES[UNIMOD:21]TIDEK", "PEPTIDEK" * 4 + "PEK"],
            "nce": [30, 27, 30],
            "charge": [2, 3, 3],
            "fragmentation": ["HCD", "CID", "HCD"],
        }
    )
    with torch.inference_mode():
        net = _network().eval()
        for p in net.parameters():
            p.copy_(
                (torch.arange(p.numel(), dtype=torch.float32) * 1.7).sin().reshape(p.shape) * 0.3
            )
        output = MetaMorpheus().predict(
            net, [Peptide.parse(p) for p in t["peptidoform"].to_pylist()], t.to_pylist(), t["id"]
        )
    reference = [
        [0.25058, 0.83585, 0, 0.80103, 0.20542],
        [0.25472, 0.83181, 0, 0, 0.80443],
        [0.19945, 0.82679, 0, 0, 0.71249],
    ]
    for i, expected in enumerate(reference, 1):
        np.testing.assert_allclose(
            output["intensity"].to_numpy()[output["id"].to_numpy() == i][:5],
            expected,
            rtol=0,
            atol=2e-5,
        )
    result = predict_ms2(t, model="prosit-2026-metamorpheus")
    assert result["annotation"].equals(output["annotation"])
    assert result["id"].equals(output["id"])
    assert np.isfinite(result["intensity"]).all()

    mixed = predict_ms2(t.take([2, 0, 1]), model="prosit-2026-metamorpheus", batch_size=2)
    expected = pa.concat_tables([result.filter(result["id"].to_numpy() == i) for i in (3, 1, 2)])
    assert mixed.drop(["intensity"]).equals(expected.drop(["intensity"]), check_metadata=True)
    np.testing.assert_allclose(mixed["intensity"], expected["intensity"], rtol=1e-5, atol=1e-6)
