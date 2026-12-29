"""Exercise the process barrier, persisted inputs and selective restart."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest

from peptide_predictors import allocation, ce, checkpoint, generation, parallelism
from peptide_predictors.library import Digestion, _resolve, library
from peptide_predictors.registry import MODELS

if TYPE_CHECKING:
    from pathlib import Path


def test_resources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallelism, "_cores", lambda: 72)
    sizes = {k: v["library_batch_size"] for k, v in MODELS.items()}
    assert len(sizes) == 22
    assert sum(map(len, sizes.values())) == 25
    for name, spec in MODELS.items():
        assert set(sizes[name]) == set(spec["tasks"])
        assert min(sizes[name].values()) > 0
    cfg = _resolve(None, "parquet", False, "prosit-2020-hcd", None, None, None, None)
    cfg.runtime.threads = 11
    assert allocation.resources(cfg)["ce_threads"] == [3, 3, 3, 2]
    cfg.runtime.threads = 2
    assert allocation.resources(cfg)["ce_threads"] == [1] * 4
    cfg.runtime.batch_size = 128
    assert set(allocation.resources(cfg)["batch_sizes"].values()) == {128}
    cfg.collision_energy.grid = list(range(20, 42, 3))
    assert not allocation.resources(cfg)["ce_threads"]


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

    with pytest.raises(ValueError, match="persistent"):
        library(fasta=[synthetic], format="diann", resume=True, fast=True)
    with pytest.raises(ValueError, match="missing or unsafe"):
        build()
    launch = checkpoint._launch

    def fail_one(root: Path, path: Path, i: str, count: int) -> Any:
        if i == "ce-01":
            return Mock(wait=Mock(return_value=1), poll=Mock(return_value=1))
        return launch(root, path, i, count)

    monkeypatch.setattr(parallelism, "_cores", lambda: 72)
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
        (work / "targets.parquet", "does not match"),
        (work / "manifest.json", "checksum"),
        (work / "block-000000/fragments.parquet", "does not match"),
    ]:
        content = file.read_bytes()
        file.write_bytes(content + b" ")
        with pytest.raises(ValueError, match=reason):
            build()
        file.write_bytes(content)
    with monkeypatch.context() as patch:
        patch.setattr(generation, "verify", Mock(return_value=(tmp_path, {"model": "changed"})))
        with pytest.raises(ValueError, match="weights changed"):
            build()
    # A silently corrupted stream also needs replacement. The other two stay untouched.
    (work / "ce-03/intensities.parquet").write_bytes(b"corrupt")
    build()
    assert workers == [0, 2, 3, 1, 3]
    assert not work.exists()
    assert json.loads((dest / "manifest.json").read_text())["reused_ce_indices"] == [0, 2]


def test_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError), checkpoint.workspace(tmp_path / "dest", False):
        raise RuntimeError
    assert not (tmp_path / "dest.work").exists()
    running = Mock(pid=23456, poll=Mock(return_value=None))
    monkeypatch.setattr(
        checkpoint, "_launch", Mock(side_effect=[running, OSError("launch failed")])
    )
    kill = Mock()
    monkeypatch.setattr(checkpoint.os, "killpg", kill)
    pool = checkpoint.Workers(
        tmp_path, {"schedule": {"cores": 2, "slots": 2}, "threads": {"ms2": 2}}, {"ms2": tmp_path}
    )
    pool.queue("ce-00", 1)
    pool.queue("ce-01", 1)
    with pytest.raises(OSError, match="launch failed"), pool.running():
        pool.dispatch(0)
    kill.assert_called_once()
    running.wait.assert_called_once()
    monkeypatch.setattr(ce.shutil, "disk_usage", Mock(return_value=SimpleNamespace(free=1)))
    import polars as pl
    import pyarrow as pa

    table = pa.table({"x": [0]})
    monkeypatch.setattr(ce, "_groups", Mock(return_value=[(table, table)]))
    with pytest.raises(OSError, match="free bytes"):
        ce.prepare(tmp_path, pl.DataFrame({"id": [0]}), None, {})


def test_admission(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import Thread

    meta = {"threads": {"ms2": 1}, "schedule": {"cores": 3, "slots": 2}}
    pool = checkpoint.Workers(tmp_path, meta, {"rt": tmp_path, "ms2": tmp_path})
    mock = Mock(return_value=Mock(poll=Mock(return_value=0)))
    monkeypatch.setattr(checkpoint.subprocess, "Popen", mock)
    pool.queue("rt", 1)
    pool.queue("ce-00", 1)
    pool.queue("ce-01", 1)
    pool.dispatch(3)
    assert not pool.active
    pool.dispatch(1)
    assert set(pool.active) == {"rt", "ce-00"}
    assert mock.call_args.kwargs["env"]["OMP_NUM_THREADS"] == "1"
    assert mock.call_args.kwargs["start_new_session"]
    pool.dispatch(0)
    assert set(pool.active) == {"ce-01"}
    monkeypatch.setattr(checkpoint, "current_thread", Thread)
    with pytest.raises(KeyboardInterrupt), pool.running():
        checkpoint._cancel(15, None)
    assert json.loads((tmp_path / "cancelled.json").read_text()) == ["ce-01"]


def test_old(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text('{"version":1}')
    with pytest.raises(ValueError, match="incompatible"):
        checkpoint.restore(tmp_path, {}, {})


def test_waves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pool = checkpoint.Workers(
        tmp_path, {"schedule": {"cores": 6, "slots": 6}, "threads": {"ms2": 1}}, {"ms2": tmp_path}
    )
    mock = Mock(return_value=Mock(poll=Mock(return_value=0)))
    monkeypatch.setattr(checkpoint, "_launch", mock)
    pool.queue("ce-00", 1)
    pool.queue("ce-01", 1)
    pool.dispatch(0)
    assert list(pool.active) == ["ce-00"]
    assert list(pool.pending) == ["ce-01"]
    pool.wait()
    assert mock.call_count == 2


def test_aborted_layout(tmp_path: Path) -> None:
    block = tmp_path / "block-000000"
    block.mkdir()
    (block / "inputs.parquet").write_bytes(b"partial")
    assert generation._resume_layout(tmp_path, {}) == []
    assert not block.exists()


def test_missing_stream(
    tmp_path: Path, synthetic: Path, workers: list[int], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ce, "valid", Mock(return_value=False))
    with pytest.raises(ValueError, match="CE workers"):
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            out_lib=tmp_path / "saved",
            format="parquet",
            ms2_model="prosit-2020-hcd",
        )
    assert workers == list(range(4))
    assert not (tmp_path / "saved").exists()
