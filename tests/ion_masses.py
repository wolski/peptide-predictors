"""Independent scalar reference for Altimeter immonium ions, including Koina's cumulative deltas."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pyteomics.mass import nist_mass

import peptide_predictors

DATA = Path(peptide_predictors.__file__).parent / "_koina/data/altimeter"


def neutral(formula: str) -> float:
    return sum(
        nist_mass[element][0][0] * int(count or 1)
        for element, count in re.findall(r"([A-Z][a-z]?)([0-9]*)", formula)
    )


def ion_masses() -> Any:
    base = json.loads((DATA / "config.json").read_text())["immonium2composition"]
    proton = nist_mass["H+"][0][0]
    accumulated = dict.fromkeys(base, 0.0)
    ions: dict[str, tuple[float, float]] = {}
    for name in (DATA / "ion_dictionary.txt").read_text().splitlines():
        if not name.startswith("I"):
            continue
        group = re.split(r"[+-]", name)[0]
        delta = sum(
            (1 if sign == "+" else -1) * int(count or 1) * neutral(formula)
            for sign, count, formula in re.findall(r"([+-])(\d*)([A-Z][A-Z0-9]*)", name)
        )
        accumulated[group] += delta
        initial = neutral(base[group]) + proton
        ions[name] = initial + delta, initial + accumulated[group]
    return ions
