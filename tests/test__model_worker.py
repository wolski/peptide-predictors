from __future__ import annotations

import runpy
import sys
from contextlib import nullcontext
from io import BytesIO
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import numpy as np
import pytest

import peptide_predictors
from peptide_predictors.model_runtime import receive_arrays, send_arrays

if TYPE_CHECKING:
    from numpy.typing import NDArray


def test_private_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    source, dest = BytesIO(), BytesIO()
    send_arrays(source, x=np.array([1, 3]))
    source.seek(0)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=source))
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(buffer=dest))

    def double(x: NDArray[Any]) -> NDArray[Any]:
        return x * 2

    adapter = SimpleNamespace(network=Mock(return_value=nullcontext(double)))
    monkeypatch.setattr(peptide_predictors, "_adapter", Mock(return_value=adapter))
    monkeypatch.setattr(sys, "argv", ["worker", "ms2pip-hcd2021", "/test"])
    runpy.run_module("peptide_predictors._model_worker", run_name="__main__")
    dest.seek(0)
    result = receive_arrays(dest)
    assert result is not None
    assert result["values"].tolist() == [2, 6]
    monkeypatch.setattr(sys, "argv", ["worker", "unispec", "/test"])
    with pytest.raises(ValueError, match="unsupported"):
        runpy.run_module("peptide_predictors._model_worker", run_name="__main__")
    runpy.run_module("peptide_predictors._model_worker", run_name="module_import")
