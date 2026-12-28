# Arrow and Polars expose partial type signatures.
# pyright: reportUnknownMemberType=false
"""Stream one target-only property per process and join by immutable target ID."""

from __future__ import annotations

import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import _adapter, artifacts, ce  # pyright: ignore[reportPrivateUsage]
from .spectral import checksum

if TYPE_CHECKING:
    from .checkpoint import Workers

COLUMNS = {"rt": ["rt"], "im": ["ccs", "predicted_im"]}


def identity(info: dict[str, Any], task: str) -> str:
    """Bind property reuse to exact inputs, calibration, model and numeric settings."""
    meta = info["meta"]
    request = info["request"]
    return artifacts.key(
        [
            request["code"],
            info["targets"],
            task,
            meta["models"][task],
            meta["weights"][task],
            meta["settings"]["predictors"][task],
            meta["settings"]["runtime"],
            meta["calibration_sha256"] if task == "rt" else None,
            meta["threads"][task],
            meta["batch_sizes"][task],
        ]
    )


def predict(
    root: Path,
    task: str,
    path: Path,
    meta: dict[str, Any],
    progress: artifacts.Progress,
    *,
    source: Path | None = None,
) -> str:
    """Write validated batches and return the physical scale for this property."""
    from .generation import _batches  # pyright: ignore[reportPrivateUsage]

    calibration = None
    if task == "rt" and meta["calibration_sha256"]:
        ref = Path(meta["settings"]["predictors"]["rt"]["calibration"]).expanduser()
        if checksum(ref) != meta["calibration_sha256"]:
            msg = "calibration changed since planning"
            raise ValueError(msg)
        calibration = pq.ParquetFile(ref).read()
    adapter = _adapter(task, meta["models"][task], calibration)
    targets = pl.read_parquet(
        (source or root) / "targets.parquet",
        glob=False,
        columns=["id", "peptidoform", *adapter.fields],
    )
    batches = _batches(
        targets,
        adapter,
        meta["batch_sizes"][task],
        path,
        meta["settings"]["runtime"]["sort_by_length"],
        progress.threads,
    )
    tmp = root / f"{task}.partial"
    done = 0
    with ExitStack() as stack:
        writer = None
        for batch in batches:
            data = batch.select(["id", *COLUMNS[task]])
            if writer is None:
                writer = stack.enter_context(pq.ParquetWriter(tmp, data.schema, compression="zstd"))
            writer.write_table(data)
            done += len(data)
            progress.report(done)
    if done != progress.total:
        msg = f"incomplete {task} prediction"
        raise ValueError(msg)
    tmp.replace(root / f"{task}.parquet")
    return str(adapter.metadata["scale"]) if task == "rt" else "CCS (Å²), 1/K0 (V·s/cm²)"


def worker(root: Path, path: Path, task: str) -> None:
    """Skip duplicate work only when a matching, validated result exists."""
    info = json.loads((root / "manifest.json").read_text())
    meta = info["meta"]
    token = identity(info, task)
    progress = artifacts.Progress(root, task, meta["threads"][task], meta["targets"])
    cache = info["request"]["cache"]
    folder = Path(cache) / token if cache else root / task
    progress.report(0, "waiting for shared result")
    with artifacts.locked(folder):
        cached = artifacts.verified(folder, task, token) if cache else None
        table = root / f"{task}.parquet"
        if cached is None:
            progress.report(0, "loading model")
            predict(root, task, path, meta, progress)
            if cache:
                (folder / table.name).unlink(missing_ok=True)
                artifacts.link(table, folder / table.name)
                artifacts.complete(folder, task, token)
        else:
            table.unlink(missing_ok=True)
            artifacts.link(folder / table.name, table)
        artifacts.complete(
            root, task, token, seconds=perf_counter() - progress.started, shared=cached is not None
        )
    progress.report(progress.total, "shared" if cached else "complete")


def enqueue(pool: Workers) -> None:
    """Start only missing or damaged target properties."""
    info = json.loads((pool.root / "manifest.json").read_text())
    for task in COLUMNS:
        if task not in pool.paths:
            continue
        if artifacts.verified(pool.root, task, identity(info, task)) is None:
            pool.queue(task, pool.meta["threads"][task])


def join(ions: pl.DataFrame, path: Path, task: str, targets: int) -> pl.DataFrame:
    """Validate the one-to-many property mapping and preserve target and decoy order."""
    columns = COLUMNS[task]
    values = pl.read_parquet(path, glob=False).rename({"id": "pair"})
    if len(values) != targets or values["pair"].n_unique() != len(values):
        msg = f"unexpected {task} target IDs"
        raise ValueError(msg)
    ions = ions.join(values, on="pair", how="left", validate="m:1", maintain_order="left")
    valid = pl.col(columns).is_finite()
    if task == "im":
        valid &= pl.col(columns) > 0
    if not ions.select(pl.all_horizontal(valid.fill_null(False)).all()).item():
        msg = f"missing or invalid {task} values"
        raise ValueError(msg)
    return ions


def attach(pool: Workers, ions: pl.DataFrame) -> pl.DataFrame:
    """Reject missing, duplicate, extra or non-finite target properties before publication."""
    info = json.loads((pool.root / "manifest.json").read_text())
    for task in COLUMNS:
        if task not in pool.paths:
            continue
        record = artifacts.verified(pool.root, task, identity(info, task))
        if not record:
            msg = f"unverified {task} prediction"
            raise ValueError(msg)
        ions = join(ions, pool.root / f"{task}.parquet", task, pool.meta["targets"])
        pool.meta["timings"][task + "_seconds"] = record["seconds"]
        pool.meta.setdefault("shared_properties", {})[task] = record["shared"]
    return ions


if __name__ == "__main__":
    directory, model, name = sys.argv[1:]
    pa.set_cpu_count(int(os.environ["OMP_NUM_THREADS"]))
    pa.set_io_thread_count(1)
    if name.startswith("ce-"):
        ce.worker(Path(directory), Path(model), int(name[3:]))
    else:
        worker(Path(directory), Path(model), name)
