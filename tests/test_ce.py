"""Check stable layout, raw intensity streams and single-pass spline fitting."""

# pyright: reportPrivateUsage=false, reportUnknownMemberType=false
from __future__ import annotations

import json
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peptide_predictors import ce, core
from peptide_predictors.energy import fitter
from peptide_predictors.prosit import PrositHCD
from peptide_predictors.torch_models import UniSpec

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path
    from unittest.mock import MagicMock


def test_order() -> None:
    frame = pl.DataFrame({"peptidoform": ["PEPTIDEK", "AM[UNIMOD:35]K", "AAA"]})
    assert ce.ordered(frame, object(), "auto") is frame
    assert ce.ordered(frame, SimpleNamespace(sort_by_length_above=8), "auto") is frame
    assert ce.ordered(frame, object(), "always").equals(frame[[1, 2, 0]])


def test_unispec(row: dict[str, Any], modules: Callable[..., MagicMock]) -> None:
    modules("torch")
    adapter = UniSpec()
    source = pa.Table.from_pylist([row])
    rows, peptides = core.validate(source, adapter, 1)
    layout = adapter.layout(peptides, rows)
    assert layout.columns is not None
    raw = np.ones((1, adapter.math.dicsz), dtype=np.float32)
    raw[0, adapter.math.dictionary["a1"]] = 2
    infer = Mock()
    infer.return_value.numpy.return_value = raw
    signal = adapter.intensities(infer, peptides, rows)
    assert signal[0, adapter.math.dictionary["y1"]] == 0.5


def _model(labels: list[str], mass: float = 440.0) -> Mock:
    def layout(peptides: list[Any], _rows: Any) -> core.IonLayout:
        ions = np.tile(labels, (len(peptides), 1))
        return core.IonLayout(ions, np.full(ions.shape, mass), np.ones(ions.shape, dtype=bool))

    return Mock(fields=(), adapter=Mock(layout=layout))


def test_layout_errors(tmp_path: Path) -> None:
    frame = pl.DataFrame({"id": [1], "peptidoform": ["PEPTIDEK"]})
    with pytest.raises(ValueError, match="unique"):
        ce.prepare(tmp_path, pl.concat([frame, frame]), None, {})
    for model, reason in [
        (_model(["y2", "y2"]), "duplicate"),
        (_model(["y2"], -1), "mass"),
        (_model(["a1"]), "no library"),
    ]:
        with pytest.raises(ValueError, match=reason):
            ce._layout(frame.to_arrow(), model, {})
    inputs, _ = ce._layout(frame.to_arrow(), _model(["b1"]), {})
    for y, reason in [
        (np.array([[np.nan]]), "invalid CE"),
        (np.empty((0, 1)), "predicted spectra"),
    ]:
        with pytest.raises(ValueError, match=reason):
            ce._sample(Mock(intensities=Mock(return_value=y)), None, inputs, 20)


def test_merge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: list[int]) -> None:
    assert workers == []
    monkeypatch.setattr(ce, "GROUP", 4)
    monkeypatch.setattr(ce, "FIT_ROWS", 5)
    frame = pl.DataFrame({"id": [8, 6, 2, 4, 3], "peptidoform": ["PEPTIDEK"] * 5})
    grid = [20, 26, 35, 41]
    meta: dict[str, Any] = {
        "batch_sizes": {"ms2": 2},
        "ce_threads": [1] * 4,
        "timings": {},
        "excluded": {},
        "collision_energy": {"grid": grid},
        "models": {"ms2": "fake"},
    }
    ce.prepare(tmp_path, frame, _model(["y1", "a1", "b3"]), meta)
    assert meta["ce_blocks"] == [[4, 8], [1, 2]]
    assert meta["excluded"]["unsupported_ions"] == 5
    (tmp_path / "manifest.json").write_text(json.dumps({"meta": meta}))
    for i in reversed(range(4)):
        folder = tmp_path / f"ce-{i:02d}"
        folder.mkdir()
        ce.worker(tmp_path, tmp_path, i)
        assert ce.valid(tmp_path, i, meta)
        assert not ce.valid(tmp_path, i, {**meta, "collision_energy": {"grid": [1] * 4}})
        raw = pl.read_parquet(folder / "intensities.parquet")["intensity"].to_numpy()
        np.testing.assert_allclose(raw, np.tile([0, grid[i] / 50 * 2 / 173], 5))
    outputs = pl.concat(list(ce.merge(tmp_path, meta.copy())))
    expected = fitter(tuple(grid)).fit(np.array([[0.0] * 4, np.array(grid) / 50 * 2 / 173]))
    np.testing.assert_allclose(
        outputs["coefficients"].to_numpy(), np.tile(expected, (5, 1)), atol=1e-8
    )
    assert outputs["spectrum_id"].to_list() == np.repeat(frame["id"].to_numpy(), 2).tolist()
    assert outputs["source_order"].to_list() == [0, 1] * 5
    broken = {**meta, "ce_blocks": [[4, 7], [1, 2]]}
    with pytest.raises(ValueError, match="fragment count"):
        list(ce.merge(tmp_path, broken))
    with pytest.raises(ValueError, match="shared layout"):
        ce._write_blocks(
            tmp_path,
            tmp_path / "bad",
            broken,
            ce._Predictor(Mock(intensities=Mock(return_value=np.ones((2, 3)))), None, 2),
            20,
        )
    with monkeypatch.context() as patch:
        patch.setattr(ce, "FIT_ROWS", 1)
        with pytest.raises(ValueError, match="block limit"):
            list(ce.merge(tmp_path, meta))
    f = tmp_path / "ce-00" / "intensities.parquet"
    assert pq.read_schema(f).names == ["intensity"]
    assert pq.read_schema(tmp_path / "block-000000/fragments.parquet").names == ["annotation", "mz"]
    with pytest.raises(ValueError, match="identities"):
        ce._read_sample(pq.ParquetFile(f), 0, pq.read_table(f).slice(0, 8), 20, {})
    wrong = pq.read_table(f).slice(0, 4)
    pq.write_table(wrong, f, row_group_size=2)
    with pytest.raises(ValueError, match="identities"):
        list(ce.merge(tmp_path, meta.copy()))
    pq.write_table(wrong, f)
    with pytest.raises(ValueError, match="incomplete"):
        list(ce.merge(tmp_path, meta))


def test_shared_encoding_matches_complete_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every energy file must be the same, with one encoding per batch instead of four."""
    monkeypatch.setattr(ce, "GROUP", 4)
    grid = [20, 28, 34, 41]
    meta: dict[str, Any] = {
        "batch_sizes": {"ms2": 2},
        "ce_threads": [1] * 4,
        "excluded": {},
        "collision_energy": {"grid": grid},
        "models": {"ms2": "fake"},
    }
    frame = pl.DataFrame(
        {
            "id": range(5),
            "peptidoform": ["PEPTIDEK", "AAK", "GGGK", "LLLLK", "VVK"],
            "charge": [2, 3, 4, 3, 2],
            "nce": [30.0] * 5,
        }
    )
    ce.prepare(tmp_path, frame, _model(["y1", "b1"]), meta)
    (tmp_path / "manifest.json").write_text(json.dumps({"meta": meta}))

    def encode(features: dict[str, Any]) -> Any:
        return features["peptides_in"].sum(axis=1, keepdims=True).astype(np.float32)

    def decode(encoded: Any, **features: Any) -> Any:
        return (encoded + np.arange(1, 175)) * features["collision_energy_in"]

    network = Mock(encode=Mock(side_effect=encode), decode=decode)

    def predict(**features: Any) -> Any:
        return decode(encode(features), **features)

    @contextmanager
    def complete(_path: Path) -> Generator[Any]:
        yield predict

    adapter = PrositHCD()
    monkeypatch.setattr(adapter, "open", complete)
    monkeypatch.setattr(ce, "_adapter", Mock(return_value=adapter))
    digests: dict[bool, list[bytes]] = {}
    for shared in (False, True):
        opened = nullcontext(network if shared else None)
        monkeypatch.setattr(ce.encoding, "split", Mock(return_value=opened))
        for i in range(4):
            (tmp_path / f"ce-{i:02d}").mkdir(exist_ok=True)
            ce.worker(tmp_path, tmp_path, i)
        files = [tmp_path / f"ce-{i:02d}" / "intensities.parquet" for i in range(4)]
        digests[shared] = [pl.read_parquet(f)["intensity"].to_numpy().tobytes() for f in files]
    assert digests[True] == digests[False]
    assert network.encode.call_count == 3
    assert not list((tmp_path / ce.ENCODINGS).glob("*.npy"))


def test_worker_requires_manifest(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import runpy
    import sys

    monkeypatch.delitem(sys.modules, ce.__name__)
    monkeypatch.setattr(sys, "argv", [ce.__name__, str(tmp_path), str(tmp_path), "0"])
    with pytest.raises(FileNotFoundError, match=r"manifest\.json"):
        runpy.run_module(ce.__name__, run_name="__main__")


def test_protocol(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from peptide_predictors import artifacts

    final = tmp_path / "layout.json"

    def finish(_: float) -> None:
        artifacts.write(final, {"keys": ["lost"]})

    monkeypatch.setattr(ce, "sleep", finish)
    with pytest.raises(ValueError, match="missing or inconsistent"):
        list(ce._blocks(tmp_path))
    final.unlink()
    frame = pl.DataFrame({"id": [1], "peptidoform": ["PEPTIDEK"]})
    ce.prepare(tmp_path, frame, _model(["y1"]), {"excluded": {}, "batch_sizes": {"ms2": 1}})
    layout = ce.check_layout(tmp_path)
    artifacts.write(final, {**layout, "spectra": 2})
    with pytest.raises(ValueError, match="incomplete"):
        ce.check_layout(tmp_path)
    (tmp_path / "block-000000/inputs.parquet").write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="corrupt"):
        list(ce._blocks(tmp_path))
