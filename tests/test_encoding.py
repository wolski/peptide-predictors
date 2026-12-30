from __future__ import annotations

from multiprocessing import get_context
from time import sleep
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest

from peptide_predictors import encoding
from peptide_predictors.prosit import PrositHCD, PrositTOF
from peptide_predictors.ptm import PrositPTM

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from numpy.typing import NDArray

BLOCKS = 9


def _graph(monkeypatch: pytest.MonkeyPatch, adapter: Any, names: list[str]) -> None:
    definition = SimpleNamespace(node=[SimpleNamespace(name=n) for n in names])
    inputs = {"peptides_in": "peptides_in:0", "collision_energy_in": "collision_energy_in:0"}
    monkeypatch.setattr(adapter, "own_threads", lambda: True)
    monkeypatch.setattr(adapter, "frozen", Mock(return_value=(definition, inputs, "out:0")))


def test_split_feeds_each_part(
    modules: Callable[..., MagicMock], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tf = modules("tensorflow")
    session = tf.compat.v1.Session.return_value.__enter__.return_value
    session.graph.get_tensor_by_name.return_value.dtype.as_numpy_dtype = np.float32
    adapter = PrositHCD()
    _graph(monkeypatch, adapter, ["other_encoder_att/Sum_1", "encoder_att/Sum_1", "out"])
    features = {"peptides_in": np.ones((1, 30), np.int32), "collision_energy_in": np.ones((1, 1))}
    with encoding.split(adapter, tmp_path) as network:
        assert network is not None
        network.encode(features)
        fetched, feed = session.run.call_args.args
        assert fetched == "encoder_att/Sum_1:0"
        assert set(feed) == {"peptides_in:0"}
        assert feed["peptides_in:0"].dtype == np.float32
        network.decode(np.ones(3), **features)
        fetched, feed = session.run.call_args.args
        assert fetched == "out:0"
        assert set(feed) == {"encoder_att/Sum_1:0", "collision_energy_in:0"}


def test_complete_network_is_the_alternative(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    adapter = PrositHCD()
    monkeypatch.setattr(adapter, "own_threads", lambda: False)
    for model in (adapter, PrositTOF(), PrositPTM("prosit-2024-ptm")):
        with encoding.split(model, tmp_path) as network:
            assert network is None


def _value(block: int) -> NDArray[Any]:
    return np.full((3, 2), block, dtype=np.float32)


def _work(folder: Path, index: int, count: int) -> None:
    shared = encoding.SharedEncodings(folder / "encodings", index, count)

    def compute(block: int) -> NDArray[Any]:
        with (folder / f"computed-{block}").open("a") as stream:
            stream.write(f"{index}\n")
        sleep(0.01)
        return _value(block)

    for block in range(BLOCKS):
        np.testing.assert_array_equal(shared.get(block, compute, BLOCKS.__gt__), _value(block))
        shared.release(block)


def test_processes_encode_each_block_once(tmp_path: Path) -> None:
    context = get_context("spawn")
    jobs = [context.Process(target=_work, args=(tmp_path, i, 4)) for i in range(4)]
    for job in jobs:
        job.start()
    for job in jobs:
        job.join(60)
    assert [job.exitcode for job in jobs] == [0] * 4
    assert all(len((tmp_path / f"computed-{b}").read_text().split()) == 1 for b in range(BLOCKS))
    assert not list((tmp_path / "encodings").glob("*.npy"))


def test_busy_blocks_are_skipped(tmp_path: Path) -> None:
    first = encoding.SharedEncodings(tmp_path / "encodings", 0, 2)
    second = encoding.SharedEncodings(tmp_path / "encodings", 1, 2)
    computed: list[int] = []

    def compute(block: int) -> NDArray[Any]:
        if block == 0:
            # Another worker arrives while this block is being encoded. It takes the next one.
            with pytest.raises(LookupError):
                second.get(0, _stop, BLOCKS.__gt__)
        computed.append(block)
        return _value(block)

    def _stop(block: int) -> NDArray[Any]:
        assert block == 1
        raise LookupError

    first.get(0, compute, BLOCKS.__gt__)
    assert computed == [0]


def test_block_is_encoded_when_nothing_else_is_ready(tmp_path: Path) -> None:
    shared = encoding.SharedEncodings(tmp_path / "encodings", 0, 4)
    compute = Mock(side_effect=_value)
    shared.get(5, compute, Mock(return_value=False))
    compute.assert_called_once_with(5)


@pytest.mark.models
@pytest.mark.parametrize("name", ["prosit-2020-hcd", "prosit-2025-40ptm"])
def test_real_network_is_unchanged(name: str, row: dict[str, Any]) -> None:
    from peptide_predictors import _adapter, core
    from peptide_predictors.registry import verify

    path, _ = verify(name)
    adapter = _adapter("ms2", name)
    forms = ["AM[UNIMOD:35]PEPTIDEK", "SAMPLERK", "LLDEC[UNIMOD:4]AWWNR", "GGGGGGK"]
    rows = [dict(row, peptidoform=f, charge=z + 1) for z, f in enumerate(forms)]
    peptides = [core.Peptide.parse(f) for f in forms]
    batches = [
        adapter.features(peptides, [dict(r, nce=nce) for r in rows]) for nce in (20.0, 28.0, 41.0)
    ]
    with adapter.open(path) as infer:
        expected = [infer(**features) for features in batches]
    with encoding.split(adapter, path) as network:
        assert network is not None
        encoded = network.encode(batches[0])
        for features, values in zip(batches, expected, strict=True):
            np.testing.assert_array_equal(network.decode(encoded, **features), values)


def test_finished_blocks_are_read(tmp_path: Path) -> None:
    shared = encoding.SharedEncodings(tmp_path / "encodings", 0, 2)
    for block in (0, 1):
        shared.get(block, _value, BLOCKS.__gt__)
    compute = Mock()
    np.testing.assert_array_equal(shared.get(0, compute, BLOCKS.__gt__), _value(0))
    compute.assert_not_called()
