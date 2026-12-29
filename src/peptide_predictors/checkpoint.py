"""Reserve a library workspace and schedule isolated property and energy workers."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from contextlib import contextmanager, suppress
from importlib.metadata import version
from pathlib import Path
from threading import current_thread, main_thread
from time import sleep
from typing import TYPE_CHECKING, Any

from . import artifacts
from .allocation import resources
from .artifacts import checksum

if TYPE_CHECKING:
    from collections.abc import Generator

    from .config import PredictionConfig


VERSION = 4


def request(
    cfg: PredictionConfig, digest: dict[str, Any], *, include_rt: bool = True
) -> dict[str, Any]:
    """Bind restart to code, producer, source data, calibration and resources."""
    package = Path(__file__).parent
    revision = hashlib.sha256()
    files = [*package.rglob("*.py"), package / "weights.json", package / "pioneer.jl"]
    files.extend(p for p in (package / "_koina/data").rglob("*") if p.is_file())
    for file in sorted(files):
        revision.update(str(file.relative_to(package)).encode())
        revision.update(file.read_bytes())
    ref = cfg.predictors.rt.calibration if include_rt and cfg.predictors.rt else None
    return {
        "code": revision.hexdigest(),
        "producer": version("protein-fasta"),
        "digest": artifacts.key(digest),
        "calibration": checksum(Path(ref).expanduser()) if ref else None,
        "settings": cfg.model_dump(mode="json", exclude={"output"}),
        **resources(cfg, digest["counts"]["precursors"]),
    }


@contextmanager
def workspace(stored: Path, resume: bool) -> Generator[Path]:
    """Reserve an exclusive sibling workspace until the checked library is published."""
    root = Path(str(stored) + ".work")
    if not resume:
        root.mkdir()
    if root.is_symlink() or (resume and not (root / "manifest.json").is_file()):
        msg = f"missing or unsafe library workspace: {root}"
        raise ValueError(msg)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield root
        except BaseException:
            if not resume and not (root / "manifest.json").exists():
                shutil.rmtree(root)
            raise
        else:
            shutil.rmtree(root)


def seal(root: Path, identity: dict[str, Any], meta: dict[str, Any]) -> None:
    """Seal selection before any property, pairing or energy work."""
    path = root / "manifest.json"
    data = {
        "version": VERSION,
        "request": identity,
        "meta": meta,
        "targets": checksum(root / "targets.parquet"),
    }
    pending = root / "request.partial"
    artifacts.write(pending, data)
    artifacts.write(root / "manifest.sha256", checksum(pending))
    pending.replace(path)


def restore(root: Path, identity: dict[str, Any], weights: dict[str, Any]) -> dict[str, Any]:
    """Do not consume stale request or selection records."""
    info = json.loads((root / "manifest.json").read_text())
    if info.get("version") != VERSION:
        msg = "incompatible checkpoint version, use a new library destination"
        raise ValueError(msg)
    if checksum(root / "manifest.json") != json.loads((root / "manifest.sha256").read_text()):
        msg = "library workspace manifest checksum mismatch"
        raise ValueError(msg)
    if info["request"] != identity or info["targets"] != checksum(root / "targets.parquet"):
        msg = "workspace does not match inputs, settings or revision"
        raise ValueError(msg)
    if info["meta"]["weights"] != weights:
        msg = "workspace weights changed"
        raise ValueError(msg)
    return info["meta"]


def _launch(root: Path, path: Path, task: str, count: int) -> subprocess.Popen[bytes]:
    dest = root / task
    dest.mkdir(exist_ok=True)
    (dest / "complete.json").unlink(missing_ok=True)
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "TF_NUM_INTRAOP_THREADS",
        "POLARS_MAX_THREADS",
        "OMP_THREAD_LIMIT",
    ):
        env[key] = str(count)
    env.update(TF_NUM_INTEROP_THREADS="1", RAYON_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "peptide_predictors.properties", str(root), str(path), task]
    with (dest / "worker.log").open("ab") as log:
        return subprocess.Popen(  # noqa: S603
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )


def _cancel(_sig: int, _frame: Any) -> None:
    raise KeyboardInterrupt


class Workers:
    """Admit ready workers against one budget. Keep failures independent."""

    def __init__(self, root: Path, meta: dict[str, Any], paths: dict[str, Path]) -> None:
        """Own the workers for a single build."""
        self.root = root
        self.meta = meta
        self.paths = paths
        self.schedule = meta["schedule"]
        self.pending: dict[str, int] = {}
        self.active: dict[str, tuple[subprocess.Popen[bytes], int]] = {}
        self.failed: list[str] = []

    def queue(self, task: str, count: int) -> None:
        """Enqueue one model instance, with its pool size fixed for its lifetime."""
        self.pending[task] = count
        artifacts.Progress(self.root, task, count, 0).report(0, "waiting for CPU or memory")

    def dispatch(self, reserved: int, models: int = 0) -> None:
        """Never admit more threads than remain after reserving the producer."""
        for name, (proc, _) in list(self.active.items()):
            rc = proc.poll()
            if rc is not None:
                if rc:
                    self.failed.append(name)
                    artifacts.Progress(self.root, name, self.active[name][1], 0).report(0, "failed")
                del self.active[name]
        free = self.schedule["cores"] - reserved - sum(n for _, n in self.active.values())
        ce_free = self.meta["threads"]["ms2"] - sum(
            n for k, (_, n) in self.active.items() if k.startswith("ce-")
        )
        for name, count in list(self.pending.items()):
            if count > free or len(self.active) + models >= self.schedule["slots"]:
                continue
            model = "ms2" if name.startswith("ce-") else name
            if model == "ms2":
                if count > ce_free:
                    continue
                ce_free -= count
            proc = _launch(self.root, self.paths[model], name, count)
            self.active[name] = (proc, count)
            del self.pending[name]
            free -= count

    def wait(self, *, energies: bool = False) -> None:
        """Release the fitting stage as soon as all its own inputs exist."""
        while any(not energies or k.startswith("ce-") for k in (*self.pending, *self.active)):
            self.dispatch(0)
            if self.active:
                sleep(0.03)
        if not energies and self.failed:
            msg = (
                f"library workers failed verification: {self.failed}. See {self.root}/*/worker.log"
            )
            raise ValueError(msg)

    @contextmanager
    def running(self) -> Generator[None]:
        """Tear down complete child process groups on errors and cancellation."""
        previous = None
        if current_thread() is main_thread():
            previous = signal.signal(signal.SIGTERM, _cancel)
        try:
            yield
        except KeyboardInterrupt:
            artifacts.write(self.root / "cancelled.json", list(self.active))
            raise
        finally:
            if previous is not None:
                signal.signal(signal.SIGTERM, previous)
            for proc, _ in self.active.values():
                if proc.poll() is None:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
