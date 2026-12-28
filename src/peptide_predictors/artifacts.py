"""Hash and publish private, immutable library work products."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import perf_counter, time
from typing import TYPE_CHECKING, Any

from .spectral import checksum

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def write(path: Path, data: Any) -> None:
    """Expose a record only after the writer has closed it."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def key(data: Any) -> str:
    """Identify all inputs including stable ordering of sequences."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def link(source: Path, dest: Path) -> None:
    """Copy when a read-only bind mount prevents linking across devices."""
    if source.stat().st_dev == dest.parent.stat().st_dev and not source.is_symlink():
        try:
            os.link(source, dest)
            return
        except OSError as exc:
            import errno

            if exc.errno != errno.EXDEV:
                raise
    shutil.copyfile(source, dest)
    if checksum(source) != checksum(dest):
        msg = f"copy failed verification: {source}"
        raise ValueError(msg)


@contextmanager
def locked(directory: Path) -> Generator[None]:
    """Elect one writer for a given selection or property request."""
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / ".lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def complete(folder: Path, name: str, identity: str, **meta: Any) -> None:
    """Commit a single table and its identity together."""
    write(
        folder / f"{name}.json",
        {"key": identity, "sha256": checksum(folder / f"{name}.parquet"), **meta},
    )


def verified(folder: Path, name: str, identity: str) -> dict[str, Any] | None:
    """Treat partial or damaged cached outputs as missing."""
    try:
        item = json.loads((folder / f"{name}.json").read_text())
        if item["key"] == identity and checksum(folder / f"{name}.parquet") == item["sha256"]:
            return item
    except (FileNotFoundError, ValueError, KeyError, TypeError):
        return None
    return None


@dataclass
class Progress:
    """A single worker's cumulative, atomically readable progress."""

    root: Path
    task: str
    threads: int
    total: int
    started: float = field(default_factory=perf_counter)

    first: int = 0
    blocks: int = 0

    def report(self, done: int, state: str = "running") -> None:
        """Report actual completed input rows, including the first and final block."""
        if state == "running" and done:
            self.first = self.first or done
            self.blocks += 1
        write(
            self.root / f"{self.task}.progress.json",
            {
                "task": self.task,
                "pid": os.getpid(),
                "threads": self.threads,
                "state": state,
                "completed": done,
                "first_block_rows": self.first,
                "blocks": self.blocks,
                "total": self.total,
                "updated": time(),
                "elapsed": perf_counter() - self.started,
            },
        )
