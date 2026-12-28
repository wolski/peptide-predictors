"""Batch prediction from Arrow tables and verified local model artifacts."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa

from .alpha import AlphaIM, AlphaMS2, AlphaRT
from .compomics import DeepLC, IM2Deep
from .config import CollisionEnergy
from .core import run
from .energy import EnergyPredictor, evaluate_intensity
from .metamorpheus import MetaMorpheus
from .ms2pip import MS2PIP
from .prosit import PrositHCD, PrositTOF
from .ptm import PrositPTM
from .registry import MODELS
from .torch_models import Altimeter, AltimeterSplines, Chronologer, UniSpec

__all__ = ["evaluate_intensity", "predict_im", "predict_ms2", "predict_rt", "predict_splines"]
_ADAPTERS = {
    "rt": (Chronologer, DeepLC, AlphaRT),
    "ms2": (Altimeter, UniSpec, PrositHCD, PrositTOF, MetaMorpheus, MS2PIP, AlphaMS2),
    "splines": (AltimeterSplines,),
    "im": (IM2Deep, AlphaIM),
}


def _adapter(
    task: str,
    name: str,
    calibration: pa.Table | None = None,
    *,
    grid: Sequence[float] | None = None,
) -> Any:
    spec = MODELS.get(name)
    if grid is not None and not (spec and "library_sampling" in spec):
        msg = "an explicit fit grid requires a fitted MS2 model"
        raise ValueError(msg)
    if task == "splines" and spec and task not in spec["tasks"] and "ms2" in spec["tasks"]:
        return EnergyPredictor(
            _adapter("ms2", name),
            CollisionEnergy(mode="spline", grid=None if grid is None else list(grid)),
            raw=True,
        )
    if not spec or task not in spec["tasks"]:
        msg = f"unknown model {name!r} for {task}"
        raise ValueError(msg)
    if calibration is not None:
        if name != DeepLC.name:
            msg = "reference calibration is available only for deeplc"
            raise ValueError(msg)
        return DeepLC(calibration=calibration)
    if spec.get("adapter") == "prosit-ptm":
        return PrositPTM(name)
    return next(cls for cls in _ADAPTERS[task] if cls.name == name)()


def predict_rt(
    peptides: pa.Table,
    *,
    model: str = "chronologer",
    model_dir: str | Path | None = None,
    batch_size: int = 128,
    calibration: pa.Table | None = None,
) -> pa.Table:
    """Predict retention. Optional DeepLC calibration requires peptidoform and rt_minutes."""
    return run(peptides, _adapter("rt", model, calibration), model_dir, batch_size, task="rt")


def predict_ms2(
    precursors: pa.Table, *, model: str, model_dir: str | Path | None = None, batch_size: int = 128
) -> pa.Table:
    """Predict annotated spectra at the selected model's energy settings."""
    return run(precursors, _adapter("ms2", model), model_dir, batch_size, task="ms2")


def predict_splines(
    precursors: pa.Table,
    *,
    model: str = "altimeter",
    model_dir: str | Path | None = None,
    batch_size: int = 128,
    grid: Sequence[float] | None = None,
) -> pa.Table:
    """Return native curves, four-sample fits or fixed spectra. Set grid for other fit energies."""
    return run(
        precursors, _adapter("splines", model, grid=grid), model_dir, batch_size, task="splines"
    )


def predict_im(
    precursors: pa.Table,
    *,
    model: str = "im2deep",
    model_dir: str | Path | None = None,
    batch_size: int = 128,
) -> pa.Table:
    """Return CCS and inverse reduced mobility for each precursor."""
    return run(precursors, _adapter("im", model), model_dir, batch_size, task="im")
