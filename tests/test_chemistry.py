"""Compatibility of digest modifications with each model."""

from __future__ import annotations

from typing import Any

import pytest

from peptide_predictors import chemistry
from peptide_predictors.config import PredictionConfig

CARBAMIDOMETHYL = {"unimod": 4, "sites": "C"}
OXIDATION = {"unimod": 35, "sites": "M"}


def _digest(*fixed: dict[str, Any], variable: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {"request": {"modifications": {"fixed": list(fixed), "variable": variable or []}}}


def _config(ms2: str) -> PredictionConfig:
    return PredictionConfig.model_validate({"predictors": {"ms2": {"model": ms2}}})


@pytest.mark.parametrize("model", ["altimeter", "prosit-2020-hcd", "unispec"])
def test_unmodified_cysteine(model: str) -> None:
    with pytest.raises(ValueError, match="--fixed-mod"):
        chemistry.check(_config(model), _digest())
    chemistry.check(_config(model), _digest(CARBAMIDOMETHYL, variable=[OXIDATION]))


def test_models_accepting_unmodified_cysteine() -> None:
    chemistry.check(_config("alphapeptdeep"), _digest())


def test_terminal_and_residue_modifications() -> None:
    acetyl = {"unimod": 1, "sites": "n"}
    phospho = {"unimod": 21, "sites": "STY"}
    terminal = {"unimod": 2, "sites": "c"}
    rules = _digest(CARBAMIDOMETHYL, variable=[acetyl, phospho, terminal])
    chemistry.check(_config("alphapeptdeep"), rules)
    found = chemistry.problems(_config("altimeter"), rules)
    assert len(found) == 4
    assert all(item.startswith("altimeter cannot predict") for item in found)
