"""Own the lifetime of a four-energy library build and its restartable outputs."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import polars as pl

from . import ce
from .parallelism import thread_counts
from .registry import MODELS, verify
from .spectral import ORIGINS, Spectra, checksum

if TYPE_CHECKING:
    from collections.abc import Generator

    from .config import PredictionConfig

_SHARED = (
    "ions.parquet",
    "precursors.parquet",
    "fragments.parquet",
    *(f"dataset/{k}" for k in ORIGINS),
)


def resources(cfg: PredictionConfig) -> dict[str, Any]:
    """Resolve the same per-task limits for a dry run, new job or restart."""
    models = cfg.predictors.enabled()
    counts = thread_counts(models, cfg.runtime.threads)
    sizes = {
        task: cfg.runtime.batch_size or MODELS[name]["library_batch_size"][task]
        for task, name in models.items()
    }
    workers = []
    if (
        cfg.collision_energy.mode == "spline"
        and "library_sampling" in MODELS[models["ms2"]]
        and len(cfg.collision_energy.energies) == ce.POINTS
    ):
        share, extra = divmod(counts["ms2"], ce.POINTS)
        workers = [max(1, share + (i < extra)) for i in range(ce.POINTS)]
    return {"threads": counts, "batch_sizes": sizes, "ce_threads": workers}


def request(cfg: PredictionConfig, fasta: list[Path], args: list[str]) -> dict[str, Any]:
    """Bind completed work to exact code, weights, source files and settings."""
    package = Path(__file__).parent
    revision = hashlib.sha256()
    files = [*package.rglob("*.py"), package / "weights.json", package / "pioneer.jl"]
    files.extend(p for p in (package / "_koina/data").rglob("*") if p.is_file())
    for file in sorted(files):
        revision.update(str(file.relative_to(package)).encode())
        revision.update(file.read_bytes())
    ref = cfg.predictors.rt.calibration if cfg.predictors.rt else None
    return {
        "code": revision.hexdigest(),
        "producer": version("protein-fasta"),
        "fasta": [checksum(path) for path in fasta],
        "calibration": checksum(Path(ref).expanduser()) if ref else None,
        "args": args,
        "settings": cfg.model_dump(mode="json", exclude={"output"}),
        **resources(cfg),
    }


@contextmanager
def workspace(stored: Path, resume: bool) -> Generator[Path]:
    """Reserve an exclusive sibling workspace until the checked library is published."""
    root = Path(str(stored) + ".work")
    if not resume:
        root.mkdir()
    if root.is_symlink() or (resume and not (root / "manifest.json").is_file()):
        msg = f"missing or unsafe CE workspace: {root}"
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


def seal(root: Path, source: Spectra, identity: dict[str, Any]) -> None:
    """Commit prepared inputs before starting any child processes."""
    source.ions.write_parquet(root / "ions.parquet")
    info = {
        "request": identity,
        "meta": source.meta,
        "files": {name: checksum(root / name) for name in _SHARED},
    }
    tmp = root / "manifest.tmp"
    tmp.write_text(json.dumps(info, allow_nan=False))
    (root / "manifest.sha256").write_text(checksum(tmp))
    tmp.replace(root / "manifest.json")


def restore(root: Path, identity: dict[str, Any], model_dir: Path | None) -> Spectra:
    """Verify all prepared files and current weights before reusing any completed CE."""
    manifest = root / "manifest.json"
    if checksum(manifest) != (root / "manifest.sha256").read_text():
        msg = "CE workspace manifest checksum mismatch"
        raise ValueError(msg)
    info = json.loads(manifest.read_text())
    if info["request"] != identity or any(checksum(root / k) != info["files"][k] for k in _SHARED):
        msg = "CE workspace does not match inputs, settings, revision or layout"
        raise ValueError(msg)
    meta = info["meta"]
    for task, name in meta["models"].items():
        if verify(name, model_dir)[1] != meta["weights"][task]:
            msg = "CE workspace weights changed"
            raise ValueError(msg)
    return Spectra(root / "dataset", pl.read_parquet(root / "ions.parquet", glob=False), (), meta)


def _launch(root: Path, path: Path, index: int, count: int) -> subprocess.Popen[bytes]:
    dest = root / f"ce-{index:02d}"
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
    ):
        env[key] = str(count)
    env.update(TF_NUM_INTEROP_THREADS="1", RAYON_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    cmd = [sys.executable, "-m", "peptide_predictors.ce", str(root), str(path), str(index)]
    with (dest / "worker.log").open("ab") as log:
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)  # noqa: S603


def _wave(root: Path, path: Path, ids: list[int], meta: dict[str, Any]) -> None:
    active: dict[int, subprocess.Popen[bytes]] = {}
    try:
        for index in ids:
            active[index] = _launch(root, path, index, meta["ce_threads"][index])
        failed = [i for i, proc in active.items() if proc.wait() or not ce.valid(root, i, meta)]
        if failed:
            msg = (
                f"CE workers {failed} failed verification. "
                f"See {root}/ce-*/worker.log and retry with --resume"
            )
            raise ValueError(msg)
    finally:
        for proc in active.values():
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def run(root: Path, source: Spectra, path: Path) -> None:
    """Start only missing energies and expose the fit after the completion barrier."""
    meta = source.meta
    pending = [i for i in range(ce.POINTS) if not ce.valid(root, i, meta)]
    n = sum(block[1] for block in meta["ce_blocks"])
    # Include the four float32 columns and a conservative reusable output allowance.
    required = n * (4 * len(pending) + 64)
    if shutil.disk_usage(root).free < required:
        msg = f"need {required} free bytes for CE streams and the reusable library"
        raise OSError(msg)
    started = perf_counter()
    width = min(ce.POINTS, meta["threads"]["ms2"])
    for offset in range(0, len(pending), width):
        _wave(root, path, pending[offset : offset + width], meta)
    meta["timings"]["worker_wall_seconds"] = perf_counter() - started
    meta["timings"]["ce_seconds"] = [
        json.loads((root / f"ce-{i:02d}" / "complete.json").read_text())["seconds"]
        for i in range(ce.POINTS)
    ]
    meta["reused_ce_indices"] = [i for i in range(ce.POINTS) if i not in pending]
    source.batches = ce.merge(root, meta)
