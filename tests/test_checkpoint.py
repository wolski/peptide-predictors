"""Exercise the process barrier, persisted inputs and selective restart."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from peptide_predictors import checkpoint, parallelism
from peptide_predictors.library import Digestion, _resolve, library
from peptide_predictors.registry import MODELS

if TYPE_CHECKING:
    from pathlib import Path


def test_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallelism, "_cores", lambda: 32)
    sizes = {k: v["library_batch_size"] for k, v in MODELS.items()}
    assert len(sizes) == 22
    assert sum(map(len, sizes.values())) == 25
    for name, spec in MODELS.items():
        assert set(sizes[name]) == set(spec["tasks"])
        assert min(sizes[name].values()) > 0
    cfg = _resolve(None, "parquet", False, "prosit-2020-hcd", None, None, None, None)
    cfg.runtime.threads = 11
    assert checkpoint.resources(cfg)["ce_threads"] == [3, 3, 3, 2]
    cfg.runtime.threads = 2
    assert checkpoint.resources(cfg)["ce_threads"] == [1] * 4
    cfg.runtime.batch_size = 128
    assert set(checkpoint.resources(cfg)["batch_sizes"].values()) == {128}
    cfg.collision_energy.grid = list(range(20, 42, 3))
    assert not checkpoint.resources(cfg)["ce_threads"]


def test_resume(
    synthetic: Path, tmp_path: Path, workers: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    dest = tmp_path / "output"
    work = tmp_path / "output.work"

    def build(*, resume: bool = True) -> None:
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            out_lib=dest,
            format="parquet",
            ms2_model="prosit-2020-hcd",
            resume=resume,
        )

    with pytest.raises(ValueError, match="requires a fitted"):
        library(fasta=[synthetic], resume=True)
    with pytest.raises(ValueError, match="missing or unsafe"):
        build()
    launch = checkpoint._launch

    def fail_one(root: Path, path: Path, i: int, count: int) -> Any:
        if i == 1:
            return Mock(wait=Mock(return_value=1), poll=Mock(return_value=1))
        return launch(root, path, i, count)

    monkeypatch.setattr(parallelism, "_cores", lambda: 32)
    monkeypatch.setattr(parallelism, "profile", lambda: "linux-x86_64")
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_launch", fail_one)
        with pytest.raises(ValueError, match="failed verification"):
            build(resume=False)
    assert not dest.exists()
    assert workers == [0, 2, 3]
    with pytest.raises(FileExistsError):
        build(resume=False)
    for file, reason in [
        (synthetic, "does not match"),
        (work / "manifest.json", "checksum"),
        (work / "fragments.parquet", "does not match"),
    ]:
        content = file.read_bytes()
        file.write_bytes(content + b" ")
        with pytest.raises(ValueError, match=reason):
            build()
        file.write_bytes(content)
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "verify", Mock(return_value=(tmp_path, {"model": "changed"})))
        with pytest.raises(ValueError, match="weights changed"):
            build()
    # A silently corrupted stream also needs replacement. The other two stay untouched.
    (work / "ce-03/values.f32").write_bytes(b"corrupt")
    build()
    assert workers == [0, 2, 3, 1, 3]
    assert not work.exists()
    assert json.loads((dest / "manifest.json").read_text())["reused_ce_indices"] == [0, 2]


def test_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError), checkpoint.workspace(tmp_path / "dest", False):
        raise RuntimeError
    assert not (tmp_path / "dest.work").exists()
    running = Mock(poll=Mock(return_value=None))
    monkeypatch.setattr(
        checkpoint, "_launch", Mock(side_effect=[running, OSError("launch failed")])
    )
    with pytest.raises(OSError, match="launch failed"):
        checkpoint._wave(tmp_path, tmp_path, [0, 1], {"ce_threads": [1, 1]})
    running.kill.assert_called_once()
    running.wait.assert_called_once()
    monkeypatch.setattr(checkpoint.shutil, "disk_usage", Mock(return_value=SimpleNamespace(free=1)))
    with pytest.raises(OSError, match="free bytes"):
        checkpoint.run(tmp_path, Mock(meta={"ce_blocks": [[1, 1]]}), tmp_path)
