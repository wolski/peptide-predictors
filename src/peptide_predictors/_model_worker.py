"""Run a single model with a private CPU thread pool over local NumPy streams."""

import sys
from contextlib import redirect_stdout
from pathlib import Path

from . import _adapter
from .model_runtime import receive_arrays, send_arrays
from .registry import MODELS


def main(name, path):
    spec = MODELS[name]
    if spec["extra"] not in {"prosit", "ms2pip"}:
        raise ValueError("unsupported worker model")
    model = _adapter(spec["tasks"][0], name)
    source, dest = sys.stdin.buffer, sys.stdout.buffer
    with redirect_stdout(sys.stderr), model.network(Path(path)) as infer:
        while (features := receive_arrays(source)) is not None:
            send_arrays(dest, values=infer(**features))


if __name__ == "__main__":
    main(*sys.argv[1:])
