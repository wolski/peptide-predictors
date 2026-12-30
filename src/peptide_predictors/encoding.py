"""Compute the energy-independent part of a network once and share it between energy workers."""

# TensorFlow has no complete type information.
from __future__ import annotations

import fcntl
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from numpy.typing import NDArray

PEPTIDE_INPUTS = frozenset({"peptides_in", "modified_sequence", "mod_gain", "mod_loss"})


class SplitNetwork:
    """Run one frozen graph in two parts that meet at the encoded peptides."""

    def __init__(self, session: Any, inputs: dict[str, str], encoded: str, output: str) -> None:
        """Keep the input, meeting point and output tensor names."""
        self.session = session
        self.inputs = inputs
        self.encoded = encoded
        self.output = output

    def _feed(self, features: dict[str, NDArray[Any]], peptide: bool) -> dict[str, NDArray[Any]]:
        dtype = self.session.graph.get_tensor_by_name
        return {
            name: np.asarray(features[key], dtype(name).dtype.as_numpy_dtype)
            for key, name in self.inputs.items()
            if (key in PEPTIDE_INPUTS) == peptide
        }

    def encode(self, features: dict[str, NDArray[Any]]) -> NDArray[Any]:
        """Evaluate the part that depends only on the peptides."""
        return self.session.run(self.encoded, self._feed(features, peptide=True))

    def decode(self, encoded: NDArray[Any], **features: NDArray[Any]) -> NDArray[Any]:
        """Complete the prediction for the requested charges and energies."""
        return self.session.run(
            self.output, {self.encoded: encoded, **self._feed(features, peptide=False)}
        )


@contextmanager
def split(adapter: Any, path: Path) -> Generator[SplitNetwork | None]:
    """Open the two-part graph, or nothing for models without a checked meeting point."""
    encoder = getattr(adapter, "encoder_output", None)
    if encoder is None or not adapter.own_threads():
        yield None
        return
    import tensorflow as tf

    definition, inputs, output = adapter.frozen(path)
    (node,) = [n.name for n in definition.node if ("/" + n.name).endswith("/" + encoder)]
    graph = tf.Graph()
    with graph.as_default(), tf.device("/CPU:0"):
        tf.import_graph_def(definition, name="")
    threads = tf.config.threading
    config = tf.compat.v1.ConfigProto(
        device_count={"GPU": 0},
        intra_op_parallelism_threads=threads.get_intra_op_parallelism_threads(),
        inter_op_parallelism_threads=threads.get_inter_op_parallelism_threads(),
    )
    with tf.compat.v1.Session(graph=graph, config=config) as session:
        yield SplitNetwork(session, inputs, node + ":0", output)


class SharedEncodings:
    """Let each block be encoded by whichever energy worker reaches it first.

    A worker holds the lock of a block while encoding it. The system releases the lock if that
    worker dies, so the others can never wait for a result that nobody is computing.
    """

    def __init__(self, folder: Path, index: int, count: int) -> None:
        """Identify this worker among all energies of the build."""
        self.folder = folder
        self.index = index
        self.count = count
        folder.mkdir(exist_ok=True)

    def _path(self, block: int) -> Path:
        return self.folder / f"{block:06d}.npy"

    @contextmanager
    def _lock(self, block: int, *, wait: bool) -> Generator[bool]:
        with self._path(block).with_suffix(".lock").open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
            except BlockingIOError:
                yield False
            else:
                yield True

    def _write(self, block: int, value: NDArray[Any]) -> None:
        partial = self._path(block).with_suffix(".partial")
        with partial.open("wb") as stream:
            np.save(stream, value)
        partial.replace(self._path(block))

    def get(
        self, block: int, compute: Callable[[int], NDArray[Any]], ready: Callable[[int], bool]
    ) -> NDArray[Any]:
        """Encode one free block among those needed next, then return the requested block."""
        for ahead in range(block, block + self.count):
            if not ready(ahead):
                break
            if self._path(ahead).exists():
                continue
            with self._lock(ahead, wait=False) as held:
                if held and not self._path(ahead).exists():
                    self._write(ahead, compute(ahead))
                    break
        with self._lock(block, wait=True):
            if not self._path(block).exists():
                self._write(block, compute(block))
            return np.load(self._path(block), allow_pickle=False)

    def release(self, block: int) -> None:
        """Remove an encoding once every energy has used it."""
        with self._lock(block, wait=True):
            self._path(block).with_suffix(f".used-{self.index}").touch()
            if len(list(self.folder.glob(f"{block:06d}.used-*"))) == self.count:
                self._path(block).unlink()
