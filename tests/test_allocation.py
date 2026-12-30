"""The HYE allocation, one core and the concurrency threshold."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from peptide_predictors import allocation, parallelism
from peptide_predictors.library import _resolve

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize(
    ("membership", "folder", "limit"),
    [
        ("0::/pool/job", "pool/job", "memory.max"),
        ("3:memory:/pool/job", "memory/pool/job", "memory.limit_in_bytes"),
    ],
)
def test_memory_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, membership: str, folder: str, limit: str
) -> None:
    group = tmp_path / "membership"
    group.write_text(membership)
    job = tmp_path / folder
    job.mkdir(parents=True)
    paths = parallelism.cgroup_folders(tmp_path, group, "memory")
    monkeypatch.setattr(parallelism, "cgroup_folders", Mock(return_value=paths))
    (job / limit).write_text("max")
    (job.parent / limit).write_text("4096")
    assert allocation.memory_limit() == 4096
    (job / limit).write_text("2048")
    assert allocation.memory_limit() == 2048


@pytest.mark.parametrize(
    "model", ["altimeter", "prosit-2020-hcd", "prosit-2025-40ptm", "alphapeptdeep"]
)
def test_budget(monkeypatch: pytest.MonkeyPatch, model: str) -> None:
    monkeypatch.setattr(parallelism, "_cores", lambda: 48)
    monkeypatch.setattr(parallelism, "profile", lambda: "linux-arm64")
    monkeypatch.setattr(allocation, "memory_limit", lambda: 104 * allocation.GIB)
    cfg = _resolve(None, "parquet", False, model, None, None, None, None)
    plan = allocation.resources(cfg)
    assert plan["threads"] == {"rt": 4, "im": 6, "ms2": 12}
    assert plan["ce_threads"] == ([] if model == "altimeter" else [3] * 4)
    assert plan["schedule"]["layout"] == 2
    assert sum(plan["threads"].values()) + plan["schedule"]["layout"] == 24
    processes = 3 if model == "altimeter" else 1
    assert plan["schedule"]["ms2_processes"] == processes
    assert plan["schedule"]["slots"] == 2 + (processes if model == "altimeter" else 4)
    monkeypatch.setattr(allocation, "memory_limit", lambda: 5 * allocation.GIB)
    small = allocation.resources(cfg)["schedule"]
    assert small["slots"] == small["ms2_processes"] == 1


def test_processes_use_the_measured_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallelism, "_cores", lambda: 84)
    monkeypatch.setattr(allocation, "memory_limit", lambda: 72 * allocation.GIB)
    cfg = _resolve(None, "parquet", False, "altimeter", None, None, None, None)
    cfg.runtime.threads = 24
    for host, processes in (("linux-arm64", 6), ("linux-x86_64", 1)):
        monkeypatch.setattr(parallelism, "profile", lambda host=host: host)
        cfg.predictors.rt = cfg.predictors.im = None
        assert allocation.resources(cfg)["schedule"]["ms2_processes"] == processes


def test_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _resolve(None, "parquet", False, "prosit-2020-hcd", None, None, None, None)
    cfg.runtime.threads = 32
    for n in range(1, 33):
        monkeypatch.setattr(parallelism, "_cores", lambda n=n: n * 2)
        plan = allocation.resources(cfg)
        assert plan["schedule"]["cores"] == n
        if n >= 7:
            assert sum(plan["threads"].values()) + plan["schedule"]["layout"] == n
            assert sum(plan["ce_threads"]) == plan["threads"]["ms2"]
        else:
            assert plan["ce_threads"] == [1] * 4
        if n == 7:
            assert plan["threads"] == {"rt": 1, "im": 1, "ms2": 4}
