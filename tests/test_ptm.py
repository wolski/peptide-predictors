from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_ms2, predict_rt
from peptide_predictors.core import Peptide
from peptide_predictors.ptm import PrositPTM

if TYPE_CHECKING:
    from collections.abc import Callable
    from unittest.mock import MagicMock

data = np.load(Path(__file__).with_name("ptm.npz"), allow_pickle=False)
integration = pytest.mark.skipif("PEPTIDE_MODELS" not in os.environ, reason="set PEPTIDE_MODELS")


def example() -> pa.Table:
    return pa.table(
        {
            "id": [12, 6],
            "peptidoform": data["peptide_sequences"].ravel(),
            "charge": data["precursor_charges"].ravel(),
            "nce": data["collision_energies"].ravel(),
            "fragmentation": data["fragmentation_types"].ravel(),
        }
    )


def test_ptm_features() -> None:
    rows = example().to_pylist()
    feats = PrositPTM("prosit-2024-ptm").features(
        [Peptide.parse(r["peptidoform"]) for r in rows], rows
    )
    for key, arr in feats.items():
        np.testing.assert_array_equal(arr, data[key].reshape(arr.shape))


@pytest.mark.models
@integration
def test_ptm_2024_reference() -> None:
    out = predict_ms2(example(), model="prosit-2024-ptm")
    mask = data["intensities"] >= 0
    np.testing.assert_array_equal(out["annotation"], data["annotation"][mask])
    np.testing.assert_allclose(out["intensity"], data["intensities"][mask], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(
        np.asarray(out["mz"], dtype=np.float64).astype("float32"),
        data["mz"][mask].astype("float32"),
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
def test_ptm_irt_published_tolerance() -> None:
    out = predict_rt(example(), model="prosit-2024-ptm-irt")
    np.testing.assert_allclose(out["rt"], data["irt"].ravel(), atol=1e-6, rtol=0)


@pytest.mark.models
@integration
@pytest.mark.parametrize(
    "model", ["2024-ptm", "2025-40ptm", "2025-22ptm", "2025-ptm1", "2025-ptm2", "2025-lac"]
)
def test_ptm_pair_execution(model: str) -> None:
    table = example()
    if model.endswith(("ptm1", "lac", "ptm2")):
        modified = "PEPM[UNIMOD:35]TIDEK" if model.endswith("ptm2") else "PEPTIDEK[UNIMOD:2114]"
        table = table.set_column(1, "peptidoform", pa.array(["PEPTIDEK", modified])).append_column(
            "instrument", pa.array(["Lumos", "Astral"])
        )
    model = "prosit-" + model
    ms = predict_ms2(table, model=model)
    rt = predict_rt(table, model=model + "-irt")
    assert rt["id"].equals(table["id"])
    assert rt.schema.metadata[b"scale"] == b"iRT"
    assert np.isfinite(rt["rt"]).all()
    assert np.ptp(np.asarray(rt["rt"], dtype=np.float64)) > 0
    for key in [12, 6]:
        y = np.asarray(ms["intensity"], dtype=np.float64)[
            np.asarray(ms["id"], dtype=np.int64) == key
        ]
        assert len(y) > 0
        assert np.max(y) == 1
        assert np.min(y) >= 0
    if model in ("prosit-2024-ptm", "prosit-2025-22ptm"):
        assert b"validation" in rt.schema.metadata
        assert np.max(np.abs(np.asarray(rt["rt"], dtype=np.float64) - data["irt"].ravel())) < 0.0001


@pytest.mark.models
@integration
def test_metamorpheus_network() -> None:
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
            np.asarray(output["intensity"], dtype=np.float64)[
                np.asarray(output["id"], dtype=np.int64) == i
            ][:5],
            expected,
            rtol=0,
            atol=2e-5,
        )
    result = predict_ms2(t, model="prosit-2026-metamorpheus")
    assert result["annotation"].equals(output["annotation"])
    assert result["id"].equals(output["id"])
    assert np.isfinite(result["intensity"]).all()

    mixed = predict_ms2(t.take([2, 0, 1]), model="prosit-2026-metamorpheus", batch_size=2)
    expected = pa.concat_tables(
        [result.filter(np.asarray(result["id"], dtype=np.int64) == i) for i in (3, 1, 2)]
    )
    assert mixed.drop(["intensity"]).equals(expected.drop(["intensity"]), check_metadata=True)
    np.testing.assert_allclose(mixed["intensity"], expected["intensity"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "name", ["prosit-2025-40ptm", "prosit-2025-lac", "prosit-2025-lac-irt", "prosit-2024-ptm-irt"]
)
def test_encoder_and_output(name: str, row: dict[str, Any]) -> None:
    from unittest.mock import MagicMock

    model = PrositPTM(name)
    peptide = Peptide.parse(row["peptidoform"])
    model.validate(peptide, row)
    if not model.is_rt:
        with pytest.raises(ValueError, match="HCD or CID"):
            model.validate(peptide, {**row, "fragmentation": "invalid"})
        if model.lac:
            with pytest.raises(ValueError, match="expected Lumos"):
                model.validate(peptide, {**row, "instrument": "invalid"})
    features = model.features([peptide], [row])
    if model.lac:
        assert features["input_1" if model.is_rt else "modified_sequence"][0, 2] == 23
    else:
        assert features["mod_gain"][0, 2].sum() > 6
    fake = MagicMock(return_value=np.ones((1, 1 if model.is_rt else 174)))
    table = model.predict(fake, [peptide], [row], pa.array([17]))
    assert len(table) == (1 if model.is_rt else 36)
    fake.return_value = np.full((1, 174), np.nan)
    with pytest.raises(ValueError, match="nonfinite"):
        model.predict(fake, [peptide], [row], pa.array([17]))


def test_native_mass_and_terminal_gain() -> None:
    from peptide_predictors.ptm import encode, mass_sequence

    p = Peptide.parse("[UNIMOD:1]-PEPTIDE")
    assert mass_sequence(p).startswith("[+42.010")
    assert encode([p])[1][0, 0].sum() > 0


@pytest.mark.parametrize("model_name", ["prosit-2025-lac", "prosit-2025-40ptm"])
def test_ptm_network_interfaces(
    modules: Callable[..., MagicMock], model_name: str, tmp_path: Path
) -> None:

    tf = modules("tensorflow")
    model = PrositPTM(model_name)
    spec = SimpleNamespace(name="seq", dtype="int")
    if model.tokenized:
        meta = tf.compat.v1.saved_model.loader.load.return_value
        meta.signature_def = {
            "serving_default": SimpleNamespace(inputs={"seq": spec}, outputs={"output": spec})
        }
        tf.Graph.return_value.get_tensor_by_name.return_value.dtype.as_numpy_dtype = np.int64
        tf.compat.v1.Session.return_value.__enter__.return_value.run.return_value = np.ones(1)
    else:
        fn = tf.saved_model.load.return_value.signatures["serving_default"]
        fn.structured_input_signature = ((), {"seq": spec})
        fn.return_value = {"out": SimpleNamespace(numpy=lambda: np.ones(1))}
    with model.network(tmp_path) as infer:
        with pytest.raises(ValueError, match="incorrect PTM inputs"):
            infer(bad=np.arange(2))
        assert infer(seq=np.arange(2)).item() == 1


def test_frozen_graph_reads_the_value_before_identity(
    modules: Callable[..., MagicMock], tmp_path: Path
) -> None:
    modules("tensorflow")
    convert = modules("tensorflow.python.framework.convert_to_constants")
    function = convert.convert_variables_to_constants_v2.return_value
    function.inputs = [SimpleNamespace(name="mod_gain:0")]
    function.outputs = [SimpleNamespace(name="Identity:0")]
    function.graph.as_graph_def.return_value.node = [
        SimpleNamespace(name="Identity", op="Identity", input=["out:0", "^NoOp"]),
        SimpleNamespace(name="out", op="Reshape", input=[]),
    ]
    _, inputs, output = PrositPTM.frozen(tmp_path)
    assert inputs == {"mod_gain": "mod_gain:0"}
    assert output == "out:0"
