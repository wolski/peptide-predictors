"""Use a separate local process for incompatible native thread pools."""

import os
import subprocess
import sys
from contextlib import contextmanager
from io import BytesIO

import numpy as np


class TensorFlowCPU:
    @contextmanager
    def open(self, path):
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
        if current == (count, 1):
            with self.network(path) as infer:
                yield infer
        else:
            with isolated(self.name, path) as infer:
                yield infer


def send_arrays(stream, **arrays):
    buffer = BytesIO()
    np.savez(buffer, **arrays)
    stream.write(f"{buffer.tell()}\n".encode("ascii"))
    stream.write(buffer.getbuffer())
    stream.flush()


def receive_arrays(stream):
    size = stream.readline()
    if not size:
        return None
    with np.load(BytesIO(stream.read(int(size))), allow_pickle=False) as arrays:
        return dict(arrays)


@contextmanager
def isolated(name, path):
    """One fresh interpreter per conflicting model. Reuse weights for every batch."""
    command = [sys.executable, "-m", "peptide_predictors._model_worker", name, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:

        def infer(**features):
            send_arrays(proc.stdin, **features)
            response = receive_arrays(proc.stdout)
            if response is None:
                raise RuntimeError(f"Inference worker exited during {name} prediction")
            return response["values"]

        try:
            yield infer
        finally:
            proc.stdin.close()
        if proc.wait():
            raise RuntimeError(f"Inference worker failed for {name}")
