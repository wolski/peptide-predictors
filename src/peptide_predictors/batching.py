"""Predict ordered batches in this process or in several processes with narrow thread pools."""

from __future__ import annotations

from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from multiprocessing import get_context
from typing import TYPE_CHECKING, Any

from . import core
from .parallelism import apply_torch_threads, thread_scope

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from concurrent.futures import Future
    from pathlib import Path

    import polars as pl
    import pyarrow as pa


class _Model:
    """Hold one open model for the lifetime of a worker process."""

    predict: Callable[[pa.Table], pa.Table]
    resources = ExitStack()


def _predict(adapter: Any, infer: Any, batch: pa.Table) -> pa.Table:
    rows, peptides = core.validate(batch, adapter, len(batch))
    return adapter.predict(infer, peptides, rows, batch["id"])


def _open(adapter: Any, path: Path, threads: int) -> None:
    infer = _Model.resources.enter_context(adapter.open(path))
    apply_torch_threads(threads)
    _Model.predict = lambda batch: _predict(adapter, infer, batch)


def _run(batch: pa.Table) -> pa.Table:
    return _Model.predict(batch)


def serial(
    inputs: pl.DataFrame, adapter: Any, size: int, path: Path, threads: int
) -> Iterator[pa.Table]:
    """Keep one runtime open and materialize Python rows only for the current batch."""
    with thread_scope(threads), adapter.open(path) as infer:
        apply_torch_threads(threads)
        for chunk in inputs.iter_slices(size):
            yield _predict(adapter, infer, chunk.to_arrow())


def parallel(
    inputs: pl.DataFrame, adapter: Any, size: int, path: Path, threads: int, processes: int
) -> Iterator[pa.Table]:
    """Return batches in input order, with a bounded number waiting for the consumer."""
    pending: deque[Future[pa.Table]] = deque()
    # New processes read their pool sizes from the environment set by this scope.
    with thread_scope(threads):
        pool = ProcessPoolExecutor(
            processes, get_context("spawn"), initializer=_open, initargs=(adapter, path, threads)
        )
        try:
            for chunk in inputs.iter_slices(size):
                pending.append(pool.submit(_run, chunk.to_arrow()))
                if len(pending) > 2 * processes:
                    yield pending.popleft().result()
            while pending:
                yield pending.popleft().result()
        finally:
            pool.shutdown(cancel_futures=True)
