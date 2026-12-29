"""Resolve a search window against saved precursor coverage before fragment ranking."""

from typing import Any

import polars as pl
from pydantic import PositiveInt

from .config import Mass, PredictionConfig, Settings, capabilities


class Limits(Settings):
    """Inclusive precursor bounds. Missing values inherit the prediction window."""

    min_pep_len: PositiveInt | None = None
    max_pep_len: PositiveInt | None = None
    min_pr_charge: PositiveInt | None = None
    max_pr_charge: PositiveInt | None = None
    min_pr_mz: Mass | None = None
    max_pr_mz: Mass | None = None


def model_limits(cfg: PredictionConfig) -> tuple[int, int, list[int]]:
    """Intersect the capabilities of every predictor used for this library."""
    models = [
        capabilities(model, task, cfg.instrument.name)
        for task, model in cfg.predictors.enabled().items()
    ]
    low = max(m["length"][0] for m in models)
    high = min(m["length"][1] for m in models)
    allowed: list[set[int]] = [set(m["charges"]) for m in models if "charges" in m]
    return low, high, sorted(allowed[0].intersection(*allowed[1:]))


def _coverage(cfg: PredictionConfig, request: dict[str, Any]) -> tuple[Limits, list[int]]:
    low, high, allowed = model_limits(cfg)
    peptides = request["peptides"]
    precursors = request["precursors"]
    charges = sorted(
        set(precursors["charges"]).intersection(allowed, cfg.precursors.charges or allowed)
    )
    if not charges:
        msg = "no supported precursor charges in saved predictions"
        raise ValueError(msg)
    minimum = [precursors["min_mz"], cfg.precursors.min_mz]
    maximum = [precursors["max_mz"], cfg.precursors.max_mz]
    return Limits(
        min_pep_len=max(low, peptides["min_length"], cfg.peptides.min_length or low),
        max_pep_len=min(high, peptides["max_length"], cfg.peptides.max_length or high),
        min_pr_charge=charges[0],
        max_pr_charge=charges[-1],
        min_pr_mz=max((v for v in minimum if v is not None), default=None),
        max_pr_mz=min((v for v in maximum if v is not None), default=None),
    ), charges


def _resolve(bounds: Limits, charges: list[int], requested: Limits) -> Limits:
    saved = bounds.model_dump()
    supplied = requested.model_dump(exclude_none=True)
    for name, value in supplied.items():
        limit = saved[name]
        if limit is not None and (value < limit if name.startswith("min_") else value > limit):
            msg = f"{name}={value} exceeds saved coverage ({limit}). Rebuild predictions first."
            raise ValueError(msg)
    resolved = Limits.model_validate({**saved, **supplied})
    if requested.min_pr_charge is not None or requested.max_pr_charge is not None:
        wanted = range(resolved.min_pr_charge or 1, (resolved.max_pr_charge or 1) + 1)
        missing = sorted(set(wanted).difference(charges))
        if missing:
            msg = f"missing precursor charges {missing}. Rebuild predictions first."
            raise ValueError(msg)
    return resolved


def select(
    rows: pl.DataFrame, cfg: PredictionConfig, request: dict[str, Any], requested: Limits
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Select by target properties. Retain the linked partner even at an m/z boundary."""
    bounds, charges = _coverage(cfg, request)
    targets = rows.select("pair", "peptidoform", "charge", "precursor_mz", "role").filter(
        pl.col("role") == "target"
    )
    actual = sorted(targets["charge"].unique().to_list())
    resolved = _resolve(bounds, sorted(set(charges).intersection(actual)), requested)
    total = targets.height
    supplied = requested.model_dump(exclude_none=True)
    if supplied:
        # The persisted ProForma uses numeric UniMod tags and optional N-terminal '-'.
        length = pl.col("peptidoform").str.replace_all(r"\[[^\]]+\]-?", "").str.len_chars()
        targets = targets.filter(
            length.is_between(resolved.min_pep_len, resolved.max_pep_len),
            pl.col("charge").is_in(charges),
            pl.col("charge").is_between(resolved.min_pr_charge, resolved.max_pr_charge),
            pl.col("precursor_mz").is_between(
                resolved.min_pr_mz or 0, resolved.max_pr_mz or float("inf")
            ),
        )
        if targets.is_empty():
            msg = "no target precursors match the export limits"
            raise ValueError(msg)
        rows = rows.join(targets.select("pair"), on="pair", how="semi", maintain_order="left")
    return rows, {
        "requested": supplied,
        "prediction": bounds.model_dump(),
        "prediction_charges": charges,
        "observed_charges": actual,
        "resolved": resolved.model_dump(),
        "input_targets": total,
        "excluded_targets": total - targets.height,
        "selected_targets": targets.height,
    }
