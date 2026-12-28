"""Resolve local inference budgets without importing optional model runtimes."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING

from .registry import MODELS

if TYPE_CHECKING:
    from collections.abc import Generator

_RUNTIME_LOCK = RLock()
_POOLS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TF_NUM_INTRAOP_THREADS",
)


def cgroup_folders(root: Path, group: Path, controller: str = "cpu") -> set[Path]:
    """List visible resource limits for this controller and its ancestors."""
    v1_roots = (
        (root / "cpu", root / "cpu,cpuacct", root / "cpuacct,cpu")
        if controller == "cpu"
        else (root / controller,)
    )
    folders = {root, *v1_roots}
    if group.is_file():
        for line in group.read_text().splitlines():
            _, controllers, path = line.split(":", 2)
            if controllers and controller not in controllers.split(","):
                continue
            relative = Path(path.lstrip("/"))
            if ".." in relative.parts:
                continue
            for base in v1_roots if controllers else (root,):
                folders.add(base / relative)
                folders.update(base / parent for parent in relative.parents)
    return folders


def _quota(root: Path, group: Path) -> int | None:
    """Read visible cgroup v2 and v1 CPU bandwidth limits, including parents."""
    limits: list[int] = []
    if not root.is_dir():
        return None
    for folder in cgroup_folders(root, group):
        v2 = folder / "cpu.max"
        v1 = folder / "cpu.cfs_quota_us"
        if v2.is_file():
            quota, period = v2.read_text().split()
        elif v1.is_file():
            quota = v1.read_text().strip()
            period = (folder / "cpu.cfs_period_us").read_text().strip()
        else:
            continue
        if quota not in {"max", "-1"}:
            limits.append(max(1, int(quota) // int(period)))
    return min(limits, default=None)


def _physical_cores(topology: Path, cpus: set[int]) -> int:
    """Count SMT siblings only once, even when affinity exposes a partial set."""
    siblings: set[str] = set()
    for cpu in cpus:
        path = topology / f"cpu{cpu}/topology/thread_siblings_list"
        siblings.add(path.read_text().strip() if path.is_file() else str(cpu))
    return len(siblings)


def _cores() -> int:
    count = os.cpu_count() or 1
    if sys.platform == "darwin":
        physical = subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.physicalcpu"])
        return min(count, int(physical))
    if sys.platform.startswith("linux"):
        cpus = os.sched_getaffinity(0)
        topology = Path("/sys/devices/system/cpu")
        quota = _quota(Path("/sys/fs/cgroup"), Path("/proc/self/cgroup"))
        return min(_physical_cores(topology, cpus), quota or count, count)
    return count


def profile() -> str:
    """Identify the host architecture used by the thread recommendations."""
    arch = platform.machine().lower()
    arch = {"aarch64": "arm64", "amd64": "x86_64"}.get(arch, arch)
    return f"{sys.platform}-{arch}"


def library_budget() -> int:
    """Count physical cores in the process allocation and apply the half-core limit."""
    return max(1, _cores() // 2)


def thread_counts(tasks: dict[str, str], requested: int | None) -> dict[str, int]:
    """Explicit settings also respect the half-core ceiling and backend limits."""
    budget = library_budget()
    host = profile()
    result: dict[str, int] = {}
    for task, name in tasks.items():
        spec = MODELS[name]
        recommended = spec["recommended_threads"][task].get(host, 1)
        result[task] = min(budget, spec.get("max_threads", budget), requested or recommended)
    return result


def apply_torch_threads(count: int) -> None:
    """Some loaders, notably AlphaPeptDeep, reset PyTorch on first import."""
    torch = sys.modules.get("torch")
    if torch and torch.get_num_threads() != count:
        torch.set_num_threads(count)


@contextmanager
def thread_scope(count: int) -> Generator[None]:
    """Serialise process-wide changes. Restore already loaded PyTorch and environment."""
    settings: dict[str, str] = dict.fromkeys(_POOLS, str(count))
    settings.update(
        TF_NUM_INTEROP_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
        NUMBA_NUM_THREADS="1",
        RAYON_NUM_THREADS="1",
    )
    with _RUNTIME_LOCK:
        saved = {k: os.environ.get(k) for k in settings}
        torch = sys.modules.get("torch")
        before = torch.get_num_threads() if torch else None
        os.environ.update(settings)
        try:
            apply_torch_threads(count)
            yield
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            if torch and torch.get_num_threads() != before:
                torch.set_num_threads(before)
