"""Offline CPU allocation and runtime switching, with no model downloads or imports."""

from __future__ import annotations

import os
import sys
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import _adapter, core, model_runtime, parallelism
from peptide_predictors.registry import MODELS

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from peptide_predictors.core import Peptide


def test_registry_profiles() -> None:
    caps = {"darwin-arm64": 7, "linux-x86_64": 32, "linux-arm64": 96}
    for spec in MODELS.values():
        assert set(spec["tasks"]) == spec["recommended_threads"].keys()
        for counts in spec["recommended_threads"].values():
            assert counts.keys() == caps.keys()
            for host, count in counts.items():
                assert type(count) is int
                assert 1 <= count <= min(caps[host], spec.get("max_threads", caps[host]))


@pytest.mark.parametrize(
    ("cores", "budget"), [(1, 1), (2, 1), (3, 1), (8, 4), (14, 7), (64, 32), (192, 96)]
)
def test_half_core_cap(monkeypatch: pytest.MonkeyPatch, cores: int, budget: int) -> None:
    monkeypatch.setattr(parallelism, "_cores", lambda: cores)
    monkeypatch.setattr(parallelism, "profile", lambda: "linux-x86_64")
    tasks = {"rt": "alphapeptdeep", "im": "alphapeptdeep", "ms2": "prosit-2026-metamorpheus"}
    assert parallelism.thread_counts(tasks, None) == {"rt": 1, "im": 1, "ms2": min(8, budget)}
    assert parallelism.thread_counts(tasks, 999) == dict.fromkeys(tasks, budget)
    assert parallelism.thread_counts(tasks, 1) == dict.fromkeys(tasks, 1)
    assert parallelism.thread_counts({"ms2": "ms2pip-hcd2021"}, 999) == {"ms2": min(32, budget)}


def test_unknown_host_and_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallelism, "_cores", lambda: 192)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(parallelism.platform, "machine", lambda: "aarch64")
    assert parallelism.profile() == "linux-arm64"
    monkeypatch.setattr(parallelism.platform, "machine", lambda: "unmeasured")
    assert parallelism.thread_counts({"rt": "deeplc"}, None) == {"rt": 1}


def test_cgroup_bandwidth(tmp_path: Path) -> None:
    group = tmp_path / "membership"
    assert parallelism._quota(tmp_path / "missing", group) is None
    assert parallelism._quota(tmp_path, group) is None
    group.write_text("0::/outer/inner\n")
    inner = tmp_path / "outer" / "inner"
    inner.mkdir(parents=True)
    (tmp_path / "cpu.max").write_text("max 100000")
    (inner / "cpu.max").write_text("1200000 100000")
    (inner.parent / "cpu.max").write_text("750000 100000")
    assert parallelism._quota(tmp_path, group) == 7
    group.write_text("3:memory:/foo\n4:cpu,cpuacct:/job\n")
    cpu = tmp_path / "cpu,cpuacct" / "job"
    cpu.mkdir(parents=True)
    (cpu / "cpu.cfs_period_us").write_text("100000")
    quota = cpu / "cpu.cfs_quota_us"
    quota.write_text("-1")
    assert parallelism._quota(tmp_path, group) is None
    quota.write_text("50000")
    assert parallelism._quota(tmp_path, group) == 1


def test_smt_and_affinity(tmp_path: Path) -> None:
    for cpu in range(8):
        path = tmp_path / f"cpu{cpu}" / "topology"
        path.mkdir(parents=True)
        (path / "thread_siblings_list").write_text(f"{cpu % 4},{4 + cpu % 4}\\n")
    assert parallelism._physical_cores(tmp_path, set(range(8))) == 4
    assert parallelism._physical_cores(tmp_path, {1, 5, 6}) == 2
    assert parallelism._physical_cores(tmp_path, {2, 17}) == 2


def test_restore_after_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OMP_NUM_THREADS", "16")
    monkeypatch.delenv("TF_NUM_INTEROP_THREADS", raising=False)
    old = dict(os.environ)
    counts = [8]
    torch = SimpleNamespace(get_num_threads=lambda: counts[-1], set_num_threads=counts.append)
    monkeypatch.setitem(sys.modules, "torch", torch)

    def fail_inside_scope() -> None:
        with parallelism.thread_scope(3):
            assert counts[-1] == 3
            assert os.environ["TF_NUM_INTEROP_THREADS"] == "1"
            assert os.environ["TF_NUM_INTRAOP_THREADS"] == "3"
            with parallelism.thread_scope(1):
                assert counts[-1] == 1
            assert counts[-1] == 3
            msg = "stop"
            raise ValueError(msg)

    with pytest.raises(ValueError, match="stop"):
        fail_inside_scope()
    assert old == dict(os.environ)
    assert counts == [8, 3, 1, 3, 8]


def test_incompatible_tensorflow_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    config = SimpleNamespace(
        get_intra_op_parallelism_threads=lambda: 4, get_inter_op_parallelism_threads=lambda: 1
    )
    monkeypatch.setitem(
        sys.modules, "tensorflow", SimpleNamespace(config=SimpleNamespace(threading=config))
    )
    model = _adapter("ms2", "prosit-2025-40ptm")
    monkeypatch.setattr(model, "network", Mock(return_value=nullcontext("main")))
    monkeypatch.setattr(model_runtime, "isolated", Mock(return_value=nullcontext("isolated")))
    for n, expected in [(4, "main"), (1, "isolated"), (4, "main")]:
        with parallelism.thread_scope(n), model.open(None) as infer:
            assert infer == expected


def test_tensor_stream() -> None:
    stream = BytesIO()
    features = {
        "a": np.arange(6000, dtype=np.int64).reshape(100, 60),
        "b": np.ones((5,), np.float32),
    }
    model_runtime.send_arrays(stream, **features)
    model_runtime.send_arrays(stream, values=features["a"][:, ::3])
    stream.seek(0)
    result = model_runtime.receive_arrays(stream)
    assert result is not None
    for name, v in features.items():
        np.testing.assert_array_equal(result[name], v, strict=True)
    second = model_runtime.receive_arrays(stream)
    assert second is not None
    np.testing.assert_array_equal(second["values"], features["a"][:, ::3])
    assert model_runtime.receive_arrays(stream) is None


@pytest.mark.parametrize(
    ("model", "task", "count"),
    [
        ("alphapeptdeep", "rt", 1),
        ("alphapeptdeep", "im", 3),
        ("alphapeptdeep", "ms2", 4),
        ("alphapeptdeep", "splines", 4),
        ("altimeter", "splines", 5),
        ("altimeter", "ms2", 6),
    ],
)
def test_raw_api_scope(monkeypatch: pytest.MonkeyPatch, model: str, task: str, count: int) -> None:
    monkeypatch.setattr(parallelism, "profile", lambda: "darwin-arm64")
    monkeypatch.setattr(parallelism, "_cores", lambda: 14)
    a = _adapter(task, model)
    monkeypatch.setattr(core, "verify", Mock(return_value=(None, {})))

    def opened(path: Any) -> Any:
        return nullcontext(int(os.environ["OMP_NUM_THREADS"]))

    monkeypatch.setattr(a, "open", opened)

    def batch(
        infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]], ids: Any
    ) -> pa.Table:
        assert infer == count
        return pa.table({"id": ids})

    monkeypatch.setattr(a, "predict", batch)
    src = pa.table(
        {
            "id": [1],
            "charge": [2],
            "nce": [30.0],
            "peptidoform": ["PEPTIDE"],
            "precursor_mz": [400.0],
            "instrument": ["Lumos"],
        }
    )
    result = core.run(src, a, None, 128, task=task)
    assert int(result.schema.metadata[b"threads"]) == count


def test_first_import_resets_thread_count(monkeypatch: pytest.MonkeyPatch) -> None:
    from contextlib import contextmanager

    current = [8]
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(get_num_threads=lambda: current[-1], set_num_threads=current.append),
    )
    monkeypatch.setattr(parallelism, "profile", lambda: "linux-x86_64")
    monkeypatch.setattr(parallelism, "_cores", lambda: 64)
    adapter = _adapter("rt", "alphapeptdeep")

    @contextmanager
    def load(path: Path) -> Generator[Any]:
        current.append(2)
        yield None

    def batch(
        infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]], ids: Any
    ) -> pa.Table:
        assert current[-1] == 1
        return pa.table({"id": ids})

    monkeypatch.setattr(adapter, "open", load)
    monkeypatch.setattr(adapter, "predict", batch)
    monkeypatch.setattr(core, "verify", Mock(return_value=(None, {})))
    table = pa.table({"id": [0], "peptidoform": ["PEPTIDE"]})
    core.run(table, adapter, None, 128, task="rt")
    assert current[-1] == 8


def test_worker_reuses_process(monkeypatch: pytest.MonkeyPatch) -> None:
    from peptide_predictors import model_runtime

    requests, replies = BytesIO(), BytesIO()
    for value in (1, 2):
        model_runtime.send_arrays(replies, values=np.array([value]))
    replies.seek(0)
    calls: list[Any] = []

    def open_process(command: Any, **pipes: Any) -> Any:
        calls.append(command)
        return nullcontext(SimpleNamespace(stdin=requests, stdout=replies, wait=lambda: 0))

    monkeypatch.setattr(model_runtime.subprocess, "Popen", open_process)
    with model_runtime.isolated("ms2pip-hcd2021", "path") as infer:
        for i in (1, 2):
            assert infer(tensor=np.array([i])).item() == i
    assert len(calls) == 1
    assert requests.closed


@pytest.mark.parametrize(("platform", "expect"), [("darwin", 5), ("linux", 3), ("unknown", 8)])
def test_cpu_limits(monkeypatch: pytest.MonkeyPatch, platform: str, expect: Any) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    monkeypatch.setattr(os, "sched_getaffinity", Mock(return_value={1, 2, 3, 4}), raising=False)
    monkeypatch.setattr(parallelism, "_quota", Mock(return_value=3))
    monkeypatch.setattr(parallelism, "_physical_cores", Mock(return_value=4))
    monkeypatch.setattr(parallelism.subprocess, "check_output", Mock(return_value=b"5"))
    assert parallelism._cores() == expect


def test_parent_escape_is_ignored(tmp_path: Path) -> None:
    group = tmp_path / "cgroup"
    group.write_text("0::/../unrelated")
    assert parallelism._quota(tmp_path, group) is None
