"""FASTA preparation and offline target spectral-library generation."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import redirect_stdout
from dataclasses import dataclass, fields
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal

import pyarrow.parquet as pq
from cyclopts import Parameter

from .config import PredictionConfig, load_config, preset
from .diann import write_library
from .workflow import predict


@dataclass(frozen=True)
class Digestion:
    """Options interpreted by the installed protein-fasta producer.

    Args:
        profile: Select default, HYE benchmark or MuMDIA target settings.
        enzyme: Named protease instead of a custom cut rule.
        cut: DIA-NN cleavage pairs, e.g. K*,R*,!*P.
        specificity: Full, semi or non-specific digestion.
        missed_cleavages: Maximum missed cleavage sites.
        met_excision: Also consider removal of the initiator methionine.
        min_pep_len: Minimum stripped peptide length.
        max_pep_len: Maximum stripped peptide length.
        min_mass_da: Minimum neutral mass including modifications.
        max_mass_da: Maximum neutral mass including modifications.
        fixed_mod: Fixed UniMod assignment, e.g. UniMod:4,57.021464,C. Repeatable.
        var_mod: Variable assignment, e.g. UniMod:35,15.994915,M. Repeatable.
        var_mods: Maximum variable assignments per form.
        var_combinations: Stop higher modification levels after this many combinations.
        max_forms: Maximum distinct forms per sequence.
        no_cut_after_mod: Prevent cleavage after this variable UniMod assignment.
        min_pr_charge: Minimum charge, paired with --max-pr-charge.
        max_pr_charge: Maximum charge, paired with --min-pr-charge.
        min_pr_mz: Inclusive lower precursor m/z limit.
        max_pr_mz: Inclusive upper precursor m/z limit.
        max_precursors: Stop above this many candidate ions before mass filtering.
    """

    profile: Literal["default", "hye", "mumdia"] | None = None
    enzyme: str | None = None
    cut: str | None = None
    specificity: Literal["full", "semi", "non-specific"] | None = None
    missed_cleavages: int | None = None
    met_excision: bool | None = None
    min_pep_len: int | None = None
    max_pep_len: int | None = None
    min_mass_da: float | None = None
    max_mass_da: float | None = None
    fixed_mod: list[str] | None = None
    var_mod: list[str] | None = None
    var_mods: int | None = None
    var_combinations: int | None = None
    max_forms: int | None = None
    no_cut_after_mod: list[str] | None = None
    min_pr_charge: int | None = None
    max_pr_charge: int | None = None
    min_pr_mz: float | None = None
    max_pr_mz: float | None = None
    max_precursors: int | None = None

    def arguments(self) -> list[str]:
        """Pass explicit options to the producer without copying defaults or chemistry."""
        args = []
        for field in fields(self):
            value = getattr(self, field.name)
            flag = "--" + field.name.replace("_", "-")
            if isinstance(value, bool):
                args.append(flag if value else "--no-" + flag[2:])
            elif value is not None:
                for item in value if isinstance(value, list) else [value]:
                    args.extend([flag, str(item)])
        return args


def _producer(*args: str | Path) -> str:
    # Use this environment even when the caller's PATH contains another protein-fasta.
    result = subprocess.run(
        [sys.executable, "-m", "protein_fasta.cli", *args], capture_output=True, text=True
    )
    if result.returncode:
        raise ValueError(f"protein-fasta failed: {result.stderr.strip()}")
    return result.stdout


def library(
    *,
    fasta: list[Path],
    out_lib: Path | None = None,
    digestion: Annotated[Digestion, Parameter(name="*")] = Digestion(),
    config: Path | None = None,
    model_dir: Path | None = None,
    min_fr_mz: float | None = None,
    max_fr_mz: float | None = None,
    predictor: bool = True,
    gen_spec_lib: bool = True,
    dry_run: bool = False,
) -> None:
    """Digest FASTA and predict a DIA-NN 2.7 target spectral library offline.

    Args:
        fasta: Protein FASTA input. Repeat for multiple files.
        out_lib: New fragment-level .speclib.parquet file.
        config: Prediction JSON. Defaults to Orbitrap fragment settings and Lumos HCD.
        model_dir: Directory of verified external weights.
        min_fr_mz: Override minimum fragment m/z.
        max_fr_mz: Override maximum fragment m/z.
        predictor: Predict spectra and RT (implicit).
        gen_spec_lib: Generate a target library (implicit).
        dry_run: Count precursors without loading models or creating output.
    """
    if not predictor or not gen_spec_lib:
        raise ValueError("library requires prediction and spectral-library generation")
    cfg = (
        load_config(config.read_text(encoding="utf-8"))
        if config
        else PredictionConfig(fragments=preset("orbitrap").fragments)
    )
    if not cfg.predictors.rt or not cfg.predictors.ms2:
        raise ValueError("a spectral library requires both RT and MS2 models")
    if min_fr_mz is not None:
        cfg.fragments.min_mz = min_fr_mz
    if max_fr_mz is not None:
        cfg.fragments.max_mz = max_fr_mz
    cfg = PredictionConfig.model_validate(cfg.model_dump())
    inputs = [item for path in fasta for item in ("--fasta", str(path))]
    args = ["precursors", *inputs, *digestion.arguments()]
    if dry_run:
        print(_producer(*args, "--dry-run").strip())
        return
    if out_lib is None or out_lib.suffix != ".parquet":
        raise ValueError("--out-lib must name a new .parquet file")
    if out_lib.exists() or out_lib.is_symlink():
        raise FileExistsError(f"output already exists: {out_lib}")
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_lib.parent) as tmp:
        stage = Path(tmp)
        dataset = stage / "dataset"
        source = json.loads(_producer(*args, "--out", dataset))
        if not source["counts"]["precursors"]:
            raise ValueError("FASTA selection yielded no precursors")
        projected = stage / "diann.parquet"
        _producer("convert-precursors", dataset, "--format", "diann", "--out", projected)
        results = stage / "predictions"
        cfg.output.directory = str(results)
        with redirect_stdout(sys.stderr):
            report = predict(dataset / "precursors.parquet", cfg, model_dir=model_dir)
        metadata = pq.read_schema(results / "rt.parquet").metadata or {}
        provenance = {
            "version": version("peptide-predictors"),
            "protein_fasta_version": version("protein-fasta"),
            "digest": source,
            "settings": cfg.model_dump(exclude={"output"}),
            "models": report["models"],
            "weights": {k: v["weights"] for k, v in report["outputs"].items()},
            "rt_scale": metadata.get(b"scale", b"native").decode(),
            "mobility": "1/K0" if cfg.predictors.im else "absent (zero)",
            "normalization": "base peak per retained precursor",
            "excluded": report["excluded"],
            "precursors": report["outputs"]["rt"]["rows"],
            "fragments": report["outputs"]["ms2"]["rows"],
        }
        pending = stage / "targets.parquet"
        rows = write_library(dataset, projected, results, pending, provenance)
        if rows != provenance["fragments"]:
            raise ValueError("fragment count changed during library export")
        os.link(pending, out_lib)
    print(json.dumps({"out_lib": str(out_lib), **provenance}, indent=2))
