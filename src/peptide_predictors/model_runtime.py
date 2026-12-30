"""Use a separate local process for incompatible native thread pools."""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import contextmanager
from io import BytesIO
from typing import TYPE_CHECKING, Any, BinaryIO, cast

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from numpy.typing import NDArray


class TensorFlowCPU:
    """Run TensorFlow locally with the requested CPU thread budget."""

    name: str
    if TYPE_CHECKING:
        from contextlib import AbstractContextManager

        network: Callable[[Path], AbstractContextManager[Callable[..., Any]]]

    @staticmethod
    def own_threads() -> bool:
        """Set the requested pool sizes and report whether this process can honor them."""
        count = int(os.environ.get("TF_NUM_INTRAOP_THREADS", "1"))
        loaded = "tensorflow" in sys.modules
        import tensorflow as tf

        pools = tf.config.threading
        if not loaded:
            pools.set_intra_op_parallelism_threads(count)
            pools.set_inter_op_parallelism_threads(1)
        current = pools.get_intra_op_parallelism_threads(), pools.get_inter_op_parallelism_threads()
        # TensorFlow fixes these pools at initialization. Changing the environment
        # alone after an RT prediction would silently reuse its count for MS2.
        return current == (count, 1)

    @contextmanager
    def open(self, path: Path) -> Generator[Callable[..., Any]]:
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        if self.own_threads():
            with self.network(path) as infer:
                yield infer
        else:
            with isolated(self.name, path) as infer:
                yield infer


def send_arrays(stream: BinaryIO, **arrays: NDArray[Any]) -> None:
    """Write one length-prefixed NumPy archive to the worker pipe."""
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    stream.write(f"{buffer.tell()}\n".encode("ascii"))
    stream.write(buffer.getbuffer())
    stream.flush()


def receive_arrays(stream: BinaryIO) -> dict[str, NDArray[Any]] | None:
    """Read one tensor batch, returning None at the end of the stream."""
    size = stream.readline()
    if not size:
        return None
    with np.load(BytesIO(stream.read(int(size))), allow_pickle=False) as arrays:
        return dict(arrays)


@contextmanager
def isolated(name: str, path: Path | str) -> Generator[Callable[..., Any]]:
    """One fresh interpreter per conflicting model. Reuse weights for every batch."""
    command = [sys.executable, "-m", "peptide_predictors._model_worker", name, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:  # noqa: S603 - fixed executable and argument vector, no shell
        stdin = cast("BinaryIO", proc.stdin)
        stdout = cast("BinaryIO", proc.stdout)

        def infer(**features: NDArray[Any]) -> NDArray[Any]:
            send_arrays(stdin, **features)
            response = receive_arrays(stdout)
            if response is None:
                msg = f"Inference worker exited during {name} prediction"
                raise RuntimeError(msg)
            return response["values"]

        try:
            yield infer
        finally:
            stdin.close()
        if proc.wait():
            msg = f"Inference worker failed for {name}"
            raise RuntimeError(msg)
