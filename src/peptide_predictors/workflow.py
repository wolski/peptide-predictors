"""Execute configured tasks on precursor rows and preserve a reproducible run record."""

# NumPy and Arrow stubs contain partially typed method signatures.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Generator
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from numpy.typing import NDArray
from pyteomics.mass import (  # pyright: ignore[reportMissingTypeStubs]
    fast_mass,  # pyright: ignore[reportUnknownVariableType]
    nist_mass,
)

from . import _adapter, core  # pyright: ignore[reportPrivateUsage]
from .config import Fragments, PredictionConfig, capabilities
from .energy import EnergyPredictor
from .ptm import SHIFTS
from .registry import model_root, verify
from .torch_models import Altimeter, UniSpec

_PROTON = nist_mass["H+"][0][0]


def _mass(peptide: core.Peptide) -> float:
    mods = list(peptide.mods.values())
    if peptide.nterm:
        mods.append(peptide.nterm)
    try:
        return cast(float, fast_mass(peptide.sequence)) + sum(SHIFTS[x] for x in mods)
    except KeyError as error:
        raise ValueError(f"missing local mass for UNIMOD:{error.args[0]}") from error


def _outside(value: float, low: float | None, high: float | None) -> bool:
    return (low is not None and value < low) or (high is not None and value > high)


def select_precursors(table: pa.Table, cfg: PredictionConfig) -> tuple[pa.Table, dict[str, int]]:
    """Filter supplied charge states and derive missing m/z locally from modified mass."""
    p, w = cfg.peptides, cfg.precursors
    needs_mz = bool(w.min_mz or w.max_mz or cfg.predictors.im)
    needs_charge = bool(w.charges or cfg.predictors.ms2 or cfg.predictors.im)
    if len(set(table.column_names)) != len(table.column_names):
        raise ValueError("duplicate input columns")
    fields = {"id", "peptidoform"}
    if needs_charge or (needs_mz and "precursor_mz" not in table.column_names):
        fields.add("charge")
    if missing := fields - set(table.column_names):
        raise ValueError(f"missing columns: {sorted(missing)}")
    if "precursor_mz" in table.column_names and needs_mz:
        fields.add("precursor_mz")
    ids = table["id"]
    if ids.null_count:
        raise ValueError("empty id")
    if not (
        pa.types.is_integer(ids.type)
        or pa.types.is_string(ids.type)
        or pa.types.is_large_string(ids.type)
    ):
        raise ValueError("expected string or integer id")
    seen: set[str | int] = set()
    keep: list[int] = []
    masses: list[float] = []
    excluded: Counter[str] = Counter()
    for i, row in enumerate(table.select(sorted(fields)).to_pylist()):
        key = row["id"]
        if key in seen or not str(key).strip():
            raise ValueError(f"empty or duplicate id at row {i + 1}: {key!r}")
        seen.add(key)
        try:
            peptide = core.Peptide.parse(row["peptidoform"])
            if _outside(len(peptide.sequence), p.min_length, p.max_length):
                excluded["length"] += 1
                continue
            charge: int = row.get("charge", 0)
            if "charge" in fields:
                if type(charge) is not int or charge <= 0:
                    raise ValueError("expected a positive integer charge")
                if w.charges and charge not in w.charges:
                    excluded["charge"] += 1
                    continue
            mass = None
            if p.min_mass_da or p.max_mass_da:
                mass = _mass(peptide)
                if _outside(mass, p.min_mass_da, p.max_mass_da):
                    excluded["neutral_mass"] += 1
                    continue
            if needs_mz:
                if "precursor_mz" in row:
                    mz = row["precursor_mz"]
                    if type(mz) not in (int, float) or not math.isfinite(mz) or mz <= 0:
                        raise ValueError("expected positive finite precursor_mz")
                else:
                    mz = (mass or _mass(peptide)) / charge + _PROTON
                if _outside(mz, w.min_mz, w.max_mz):
                    excluded["precursor_mz"] += 1
                    continue
                masses.append(mz)
            keep.append(i)
        except ValueError as error:
            raise ValueError(f"id={key!r}: {error}") from error
    if not keep:
        raise ValueError(f"no precursors selected ({dict(excluded)})")
    selected = table.take(keep)
    if masses and "precursor_mz" not in fields:
        selected = selected.append_column("precursor_mz", pa.array(masses))
    if cfg.predictors.ms2:
        for name, value in (
            ("instrument", cfg.instrument.name),
            ("nce", cfg.instrument.nce),
            ("fragmentation", cfg.instrument.fragmentation),
        ):
            if name not in selected.column_names:
                selected = selected.append_column(name, pa.repeat(value, len(selected)))
        methods = capabilities(cfg.predictors.ms2.model, "ms2", cfg.instrument.name)["methods"]
        for key, method in zip(
            selected["id"].to_pylist(), selected["fragmentation"].to_pylist(), strict=True
        ):
            if method not in methods:
                raise ValueError(f"id={key!r}: unsupported fragmentation {method!r}")
    return selected, dict(excluded)


def _eligible(label: str, f: Fragments, *, implicit_precursor: bool) -> bool:
    series = "Int" if label.startswith("Int/") else label[0]
    if f.ion_types and series not in f.ion_types:
        return False
    # Prosit uses y4+2. UniSpec and Altimeter use y4^2 and may append +2i.
    match = re.search(r"\^(\d+)|\+(\d+)$", label)
    charge = int(match[1] or match[2]) if match else 1
    if (
        f.charges
        and charge not in f.charges
        and not (implicit_precursor and series == "p" and not match)
    ):
        return False
    losses = re.findall(r"-\d*([A-Za-z][A-Za-z0-9]*)", label)
    return f.neutral_losses is None or not set(losses).difference(f.neutral_losses)


def select_fragments(
    table: pa.Table, f: Fragments, *, unispec_charges: dict[str | int, int] | None = None
) -> pa.Table:
    """Filter a batch of grouped spectra. Resolve ties by native fragment order."""
    mz = cast(NDArray[np.float64], table["mz"].to_numpy())
    mask = (mz >= (f.min_mz or 0)) & (mz <= (f.max_mz or np.inf))
    if f.charges or f.ion_types or f.neutral_losses is not None:
        labels = table["annotation"].combine_chunks().dictionary_encode()  # pyright: ignore[reportUnknownVariableType]
        allowed = np.array(
            [
                _eligible(x, f, implicit_precursor=unispec_charges is not None)
                for x in cast(list[str], labels.dictionary.to_pylist())
            ],
            dtype=bool,
        )
        indices = cast(NDArray[np.int32], labels.indices.to_numpy())
        mask &= allowed[indices]
        # In UniSpec a bare precursor annotation inherits the input charge.
        if unispec_charges and f.charges:
            implicit = np.array(
                [
                    x.startswith("p") and "^" not in x
                    for x in cast(list[str], labels.dictionary.to_pylist())
                ]
            )
            for i in np.flatnonzero(mask & implicit[indices]):
                mask[i] = unispec_charges[table["id"][int(i)].as_py()] in f.charges
    table = table.filter(mask)
    if not len(table):
        return table
    ids = cast(NDArray[Any], table["id"].to_numpy())
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    sizes = np.diff(np.r_[starts, len(table)])
    intensity = cast(NDArray[np.float32], table["intensity"].to_numpy())
    score = (
        cast(NDArray[np.float32], table["energy_score"].to_numpy())
        if "energy_score" in table.column_names
        else intensity
    )
    maxima = np.repeat(np.maximum.reduceat(score, starts), sizes)
    relative = np.divide(score, maxima, out=np.zeros_like(score), where=maxima > 0)
    if f.normalization == "base_peak":
        scale = np.repeat(np.maximum.reduceat(intensity, starts), sizes)
        table = table.set_column(
            table.column_names.index("intensity"),
            "intensity",
            pa.array(np.divide(intensity, scale, out=np.zeros_like(intensity), where=scale > 0)),
        )
    group = np.repeat(np.arange(len(starts)), sizes)
    order = np.arange(len(table))
    keep = relative >= (f.min_relative_intensity or 0)
    if f.top_n:
        order = np.lexsort((-score, group))
        keep[order] &= np.arange(len(table)) - np.repeat(starts, sizes) < f.top_n
    if f.min_fragments:
        keep &= np.add.reduceat(keep.astype(np.int64), starts)[group] >= f.min_fragments
    return table.take(order[keep[order]])


@contextmanager
def _threads(count: int | None) -> Generator[None, None, None]:
    """Scope runtime startup hints to this request."""
    keys = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "TF_NUM_INTRAOP_THREADS")
    saved = {key: os.environ.get(key) for key in keys}
    if count:
        os.environ.update(dict.fromkeys(keys, str(count)))
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _digest(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def predict(
    source: Path,
    config: PredictionConfig,
    *,
    model_dir: Path | None = None,
    dry_run: bool = False,
    retain_splines: bool = False,
) -> dict[str, Any]:
    """Run all enabled tasks. Dry runs check inputs and weights without opening models."""
    cfg = PredictionConfig.model_validate(config.model_dump())
    dest = Path(cfg.output.directory).expanduser()
    if not dry_run and dest.exists():
        raise FileExistsError(f"output already exists: {dest}")
    table = pq.ParquetFile(source).read()
    selected, excluded = select_precursors(table, cfg)
    inputs = {"precursors": {"path": str(source), "sha256": _digest(source)}}
    reference = None
    if cfg.predictors.rt and cfg.predictors.rt.calibration:
        path = Path(cfg.predictors.rt.calibration).expanduser()
        reference = pq.ParquetFile(path).read()
        inputs["calibration"] = {"path": str(path), "sha256": _digest(path)}
    filtering = cfg.fragments != Fragments()
    tasks = cfg.predictors.enabled()
    adapters = {
        task: _adapter(task, name, reference if task == "rt" else None)
        for task, name in tasks.items()
    }
    ms2 = adapters.get("ms2")
    if filtering and isinstance(ms2, (UniSpec, Altimeter)):
        ms2.peak_limit = None
    if isinstance(ms2, UniSpec):
        ms2.intact_by = (
            bool(cfg.fragments.ion_types)
            and set(cfg.fragments.ion_types or []) <= {"b", "y"}
            and cfg.fragments.neutral_losses == []
        )
    if ms2 is not None:
        adapters["ms2"] = EnergyPredictor(ms2, cfg.collision_energy, pioneer=retain_splines)
    size = cfg.runtime.batch_size
    prepared = {k: core.validate(selected, a, size) for k, a in adapters.items()}
    verified = {name: verify(name, model_dir) for name in set(tasks.values())}
    report: dict[str, Any] = {
        "inputs": inputs,
        "input_rows": len(table),
        "selected_rows": len(selected),
        "excluded": excluded,
        "models": tasks,
        "collision_energy": adapters["ms2"].info if ms2 is not None else None,
        "model_dir": str(model_root(model_dir).resolve()),
        "dry_run": dry_run,
    }
    if dry_run:
        return report
    unispec_charges = None
    if isinstance(ms2, UniSpec) and cfg.fragments.charges:
        unispec_charges = {row["id"]: row["charge"] for row in prepared["ms2"][0]}
    outputs: dict[str, pa.Table] = {}
    with _threads(cfg.runtime.threads):
        for task, adapter in adapters.items():
            transform = (
                partial(select_fragments, f=cfg.fragments, unispec_charges=unispec_charges)
                if filtering and task == "ms2"
                else None
            )
            outputs[task] = core.execute(
                selected,
                adapter,
                size,
                prepared[task],
                verified[adapter.name],
                cfg.runtime.sort_by_length,
                transform,
            )
    if filtering:
        peaks = outputs["ms2"]
        if not len(peaks):
            raise ValueError("no precursors passed the fragment filters")
        kept = pc.unique(peaks["id"])
        excluded["fragments"] = len(selected) - len(kept)
        for task in outputs.keys() - {"ms2"}:
            outputs[task] = outputs[task].filter(pc.is_in(outputs[task]["id"], value_set=kept))
        metadata = dict(peaks.schema.metadata or {})
        if isinstance(ms2, (UniSpec, Altimeter)):
            metadata[b"candidate_peaks"] = b"all valid ions"
        if isinstance(ms2, UniSpec):
            metadata[b"normalization"] = b"base peak before invalid-ion filtering"
        if cfg.fragments.normalization == "base_peak":
            metadata[b"normalization"] = b"base peak after eligibility filtering"
        outputs["ms2"] = peaks.replace_schema_metadata(metadata)
    dest.parent.mkdir(parents=True, exist_ok=True)
    report["outputs"] = {}
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)
        for task, result in outputs.items():
            path = stage / f"{task}.parquet"
            pq.write_table(result, path)
            info = {k.decode(): v.decode() for k, v in result.schema.metadata.items()}
            report["outputs"][task] = {
                "file": path.name,
                "rows": len(result),
                "sha256": _digest(path),
                "model_version": info["model_version"],
                "weights": json.loads(info["weights"]),
            }
        resolved = stage / "config.json"
        resolved.write_text(cfg.model_dump_json(indent=2) + "\n", encoding="utf-8")
        report["config_sha256"] = _digest(resolved)
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        dest.mkdir()
        for path in stage.iterdir():
            path.rename(dest / path.name)
    return report
