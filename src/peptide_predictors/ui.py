"""Build a portable, offline editor. No server, runtime imports or remote resources."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, get_args

from .compomics import MODS as COMPOMICS_MODS
from .config import DEFAULT_GRID, PredictionConfig, Preset, capabilities, preset
from .core import STANDARD_MODS
from .ptm import MODS, NTERM
from .registry import MODELS, weight_root
from .torch_models import Chronologer, UniSpec


def _modifications(name: str) -> str:
    """Describe adapter input restrictions using the packaged UniMod identifiers."""
    spec = MODELS[name]
    terms: set[int] = set()
    mods, required = STANDARD_MODS, True
    if name in {"deeplc", "im2deep"}:
        mods, terms, required = COMPOMICS_MODS, {1}, False
    elif name == "alphapeptdeep":
        mods = STANDARD_MODS | {("S", 21), ("T", 21), ("Y", 21), ("K", 1)}
        terms, required = {1}, False
    elif name == "chronologer":
        mods, terms, required = Chronologer.mods, {1, 737, 739}, False
    elif name == "prosit-2026-metamorpheus" or spec.get("encoder") == "atom-counts":
        mods, terms, required = MODS, NTERM, False
    elif spec.get("encoder") == "lactylation":
        mods, terms = STANDARD_MODS | {("K", 2114)}, {2114}
    elif name == "ms2pip-hcd2021":
        required = False
    items = [f"{aa}:{mod}" for aa, mod in sorted(mods)]
    items.extend(f"N-term:{mod}" for mod in sorted(terms))
    return ", ".join(items) + (". C:4 required." if required else "")


def _inventory(model_dir: Path | None) -> dict[str, Any]:
    inventory: dict[str, Any] = {}
    for name, spec in MODELS.items():
        try:
            root = weight_root(spec, model_dir)
            present = all((root / path).is_file() for path in spec["files"])
        except ImportError:
            present = False
        tasks = {
            task: capabilities(name, task, "Lumos") for task in spec["tasks"] if task != "splines"
        }
        if name == "unispec":
            tasks["ms2"]["byInstrument"] = {k: list(v) for k, v in UniSpec.allowed.items()}
        inventory[name] = {
            "tasks": tasks,
            "present": present,
            "mods": _modifications(name),
            "sampling": spec.get("library_sampling"),
        }
    return inventory


def write_editor(output: Path | None = None, model_dir: Path | None = None) -> Path:
    """Write one self-contained file, with local availability at generation time."""
    library = PredictionConfig(fragments=preset("orbitrap").fragments).model_dump()
    library["predictors"]["ms2"]["model"] = "altimeter"
    data = {
        "grid": DEFAULT_GRID,
        "schema": PredictionConfig.model_json_schema(),
        "defaults": PredictionConfig().model_dump(),
        "presets": {"library": library, **{k: preset(k).model_dump() for k in get_args(Preset)}},
        "inventory": _inventory(model_dir),
    }
    base = Path(__file__).parent
    html = (base / "editor.html").read_text(encoding="utf-8")
    html = html.replace("/* editor.css */", (base / "editor.css").read_text(encoding="utf-8"))
    html = html.replace("/* editor.js */", (base / "editor.js").read_text(encoding="utf-8"))
    html = html.replace("/* settings */", json.dumps(data).replace("<", r"\u003c"))
    if output is None:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix="peptide-", suffix=".html", delete=False
        ) as tmp:
            tmp.write(html)
            return Path(tmp.name).resolve()
    with output.open("x", encoding="utf-8") as handle:
        handle.write(html)
    return output.resolve()
