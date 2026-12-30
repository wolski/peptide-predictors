from __future__ import annotations

from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors.core import Peptide
from peptide_predictors.prosit import PrositHCD, PrositTOF

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_charge_mask_and_invalid_output(row: dict[str, Any]) -> None:
    model = PrositHCD()

    def decode(value: float) -> Any:
        infer = MagicMock(return_value=np.full((1, 174), value))
        table = model.predict(infer, [Peptide.parse(row["peptidoform"])], [row], pa.array([17]))
        features = infer.call_args.kwargs
        assert features["peptides_in"][0, 1] == 21
        assert features["precursor_charge_in"].argmax() == 1
        assert features["collision_energy_in"].item() == pytest.approx(0.3)
        return table

    spectrum = decode(1.0)
    assert len(spectrum) == 36
    assert set(spectrum["intensity"].to_pylist()) == {1.0}
    with pytest.raises(ValueError, match="non-finite"):
        decode(np.inf)


def test_serving_signatures(modules: Callable[..., MagicMock], tmp_path: Path) -> None:
    tf = modules("tensorflow")
    artifact = tmp_path / "graph"
    artifact.write_bytes(b"graph")
    with PrositHCD.network(artifact) as infer:
        infer(seq=np.ones(1))
    tf.compat.v1.GraphDef.return_value.ParseFromString.assert_called_once_with(b"graph")
    args = tf.compat.v1.Session.return_value.__enter__.return_value.run.call_args.args
    assert args[0] == "out/Reshape:0"
    assert set(args[1]) == {"seq:0"}
    fn = tf.saved_model.load.return_value.signatures["serving_default"]
    fn.return_value["out"].numpy.return_value = np.array([2])
    with PrositTOF.network(artifact) as infer:
        assert infer(seq=np.ones(1)).item() == 2


def test_frozen_graph_names(modules: Callable[..., MagicMock], tmp_path: Path) -> None:
    tf = modules("tensorflow")
    artifact = tmp_path / "graph"
    artifact.write_bytes(b"graph")
    graph, inputs, output = PrositHCD.frozen(artifact)
    assert graph is tf.compat.v1.GraphDef.return_value
    graph.ParseFromString.assert_called_once_with(b"graph")
    assert inputs["collision_energy_in"] == "collision_energy_in:0"
    assert output == "out/Reshape:0"
