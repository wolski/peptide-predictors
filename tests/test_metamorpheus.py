from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import metamorpheus as mm
from peptide_predictors.core import Peptide

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def test_integer() -> None:
    assert mm._integer(BytesIO(b"\x82\x01")) == 130
    for data in (b"", b"\xff" * 6):
        with pytest.raises(ValueError, match="TorchSharp header"):
            mm._integer(BytesIO(data))


def test_tensor_reader(
    modules: Callable[..., MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    torch = modules("torch")
    net = MagicMock()
    param = MagicMock(shape=(1,))
    param.numel.return_value = 1
    net.named_parameters.return_value = [("k", param)]
    monkeypatch.setattr(mm, "_network", lambda: net)
    path = tmp_path / "weights"
    valid = bytes([1, 1, ord("k"), 6, 1, 1]) + np.array([1.5], dtype="<f4").tobytes()
    path.write_bytes(valid)
    with mm.MetaMorpheus.open(path) as loaded:
        assert loaded is net.eval.return_value
    assert torch.from_numpy.call_args.args[0].item() == 1.5
    param.copy_.assert_called_once()
    for data in (bytes([0]), valid + b"?", valid[:3] + bytes([4])):
        path.write_bytes(data)
        with pytest.raises(ValueError, match="unexpected"):
            mm._load(path)


def test_network_wiring(modules: Callable[..., MagicMock]) -> None:
    torch = modules("torch")
    torch.nn.Module = object
    torch.nn.GRU.return_value.return_value = (MagicMock(), None)
    net = mm._network()
    tokens = MagicMock(shape=(2, 32))
    net.forward(tokens, MagicMock(), MagicMock())
    assert torch.nn.GRU.call_count == 3
    torch.nn.functional.linear.assert_called_once()


def test_padding_and_charge(modules: Callable[..., MagicMock], row: dict[str, Any]) -> None:
    torch = modules("torch")

    def identity(x: Any) -> Any:
        return x

    torch.from_numpy.side_effect = identity
    model = mm.MetaMorpheus()
    peptides = [Peptide.parse("A" * n) for n in (7, 34, 45)]
    with pytest.raises(ValueError, match="HCD or CID"):
        model.validate(peptides[0], {**row, "fragmentation": "bad"})
    widths: list[int] = []

    def infer(tokens: Any, counts: Any, settings: Any) -> Any:
        width = tokens.shape[1]
        widths.append(width)
        y = MagicMock()
        y.numpy.return_value = np.ones((1, width - 3, 6))
        return y

    out = model.predict(infer, peptides, [row] * 3, pa.array([1, 2, 3]))
    assert widths == [32, 42, 52]
    assert len(out) == 4 * (6 + 33 + 44)
    assert set(out["intensity"].to_pylist()) == {1.0}
    short = model.predict(infer, [Peptide.parse("A" * 32)], [row], pa.array([1]))
    assert len(short) == 124
