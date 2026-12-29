"""Check a digest's modification rules against every selected model before any prediction."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from . import _adapter  # pyright: ignore[reportPrivateUsage]
from .core import Peptide

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .config import PredictionConfig

_CYSTEINE = "C"
_TAIL = "AAAAAAK"


def _probes(modifications: dict[str, Any]) -> Iterator[str]:
    """Write one short peptide per modified residue, and one for unmodified cysteine."""
    fixed = modifications["fixed"]
    if not any(_CYSTEINE in rule["sites"] for rule in fixed):
        yield _CYSTEINE + _TAIL
    for rule in (*fixed, *modifications["variable"]):
        tag = f"[UNIMOD:{rule['unimod']}]"
        for site in rule["sites"]:
            if site == "n":
                yield f"{tag}-A{_TAIL}"
            elif site.isupper():
                yield f"{site}{tag}{_TAIL}"


def problems(cfg: PredictionConfig, digest: dict[str, Any]) -> list[str]:
    """Name each model that would reject peptides produced by this digest."""
    row = {
        "charge": 2,
        "precursor_mz": 500.0,
        "nce": cfg.instrument.nce,
        "instrument": cfg.instrument.name,
        "fragmentation": cfg.instrument.fragmentation,
    }
    found: list[str] = []
    for task, model in cfg.predictors.enabled().items():
        adapter = _adapter(task, model)
        for probe in _probes(digest["request"]["modifications"]):
            try:
                adapter.validate(Peptide.parse(probe), row)
            except ValueError as error:
                found.append(f"{model} cannot predict this digest: {error} of {probe}")
    return found


def check(cfg: PredictionConfig, digest: dict[str, Any]) -> None:
    """Refuse incompatible chemistry before opening a model."""
    if found := problems(cfg, digest):
        found.append("Change --fixed-mod, --var-mod or --profile, or choose another model.")
        raise ValueError("\n".join(found))
