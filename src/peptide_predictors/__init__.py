"""Batch prediction from Arrow tables and verified local model artifacts."""

from pathlib import Path

import pyarrow as pa

from .core import run
from .prosit import PrositHCD, PrositTOF
from .torch_models import Altimeter, AltimeterSplines, Chronologer, UniSpec

__all__ = ["predict_ms2", "predict_rt", "predict_splines"]
_RT = {Chronologer.name: Chronologer}
_MS2 = {c.name: c for c in (Altimeter, UniSpec, PrositHCD, PrositTOF)}
_SPLINES = {AltimeterSplines.name: AltimeterSplines}


def _adapter(models, name):
    if name not in models:
        raise ValueError(f"unknown model {name!r}, expected one of {', '.join(models)}")
    return models[name]()


def predict_rt(
    peptides: pa.Table,
    *,
    model: str = "chronologer",
    model_dir: str | Path = "models",
    batch_size: int = 128,
) -> pa.Table:
    """Return one retention prediction per id. Read the scale from schema metadata."""
    return run(peptides, _adapter(_RT, model), model_dir, batch_size)


def predict_ms2(
    precursors: pa.Table, *, model: str, model_dir: str | Path = "models", batch_size: int = 128
) -> pa.Table:
    """Predict annotated spectra using each precursor's charge and normalized collision energy (nce)."""
    return run(precursors, _adapter(_MS2, model), model_dir, batch_size)


def predict_splines(
    precursors: pa.Table,
    *,
    model: str = "altimeter",
    model_dir: str | Path = "models",
    batch_size: int = 128,
) -> pa.Table:
    """Return Altimeter's ranked fragments, four coefficients and eight knots per ion."""
    return run(precursors, _adapter(_SPLINES, model), model_dir, batch_size)
