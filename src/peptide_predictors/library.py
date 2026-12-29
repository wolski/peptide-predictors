"""FASTA preparation and offline target spectral-library generation."""

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import nullcontext, redirect_stdout
from dataclasses import dataclass, fields
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Any, Literal

import polars as pl
from cyclopts import Parameter
from loguru import logger

from . import allocation, artifacts, checkpoint, chemistry, export_selection, prepared, registry
from .artifacts import checksum
from .config import (
    CollisionEnergy,
    Fragments,
    PredictionConfig,
    capabilities,
    load_config,
    preset,
)
from .core import check_nce
from .diann import Diann, original_order
from .energy import fitter
from .generation import generate
from .mumdia import MuMDIA, ordered
from .paired import PAIR_SIZE
from .pioneer import Pioneer
from .spectral import (  # pyright: ignore[reportPrivateUsage]
    VERSION,
    Spectra,
    _scan,  # pyright: ignore[reportPrivateUsage]
    publish,
)


@dataclass(frozen=True)
class Digestion:
    """Options interpreted by the installed protein-fasta producer.

    Args:
        profile: Select default or MuMDIA chemistry, or the frozen HYE benchmark settings.
        enzyme: Named protease instead of a custom cut rule.
        cut: DIA-NN cleavage pairs, e.g. K*,R*,!*P.
        specificity: Full, semi or non-specific digestion.
        missed_cleavages: Maximum missed cleavage sites (default 1, HYE 0).
        met_excision: Also consider removal of the initiator methionine.
        min_pep_len: Minimum stripped peptide length (default 7).
        max_pep_len: Maximum stripped peptide length (default 30).
        min_mass_da: Minimum neutral mass including modifications.
        max_mass_da: Maximum neutral mass including modifications.
        fixed_mod: Fixed UniMod assignment. Repeatable (default UniMod:4,57.021464,C).
        var_mod: Variable assignment, e.g. UniMod:35,15.994915,M. Repeatable.
        var_mods: Maximum variable assignments per form.
        var_combinations: Stop higher modification levels after this many combinations.
        max_forms: Maximum distinct forms per sequence.
        no_cut_after_mod: Prevent cleavage after this variable UniMod assignment.
        min_pr_charge: Minimum charge (default 1, HYE 2). DIA-NN advises 2 for timsTOF data
            unless the acquisition selects charge 1 precursors.
        max_pr_charge: Maximum charge (default 4, HYE 3).
        min_pr_mz: Inclusive lower precursor m/z limit (default 300, HYE 390).
        max_pr_mz: Inclusive upper precursor m/z limit (default 1800, HYE 1010).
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
        """Apply library limits to fresh FASTA input, preserving the frozen HYE profile."""
        args: list[str] = []
        for field in fields(self):
            value: str | float | int | bool | list[str] | None = getattr(self, field.name)
            if value is None and self.profile != "hye":
                value = _LIBRARY_LIMITS.get(field.name)
            if value is None and field.name == "fixed_mod" and self.profile in {None, "default"}:
                value = _CARBAMIDOMETHYL
            flag = "--" + field.name.replace("_", "-")
            if isinstance(value, bool):
                args.append(flag if value else "--no-" + flag[2:])
            elif value is not None:
                values: list[str | float | int] = [*value] if isinstance(value, list) else [value]
                for item in values:
                    args.extend([flag, str(item)])
        return args


_CARBAMIDOMETHYL = ["UniMod:4,57.021464,C"]
_LIBRARY_LIMITS = {
    "missed_cleavages": 1,
    "min_pep_len": 7,
    "max_pep_len": 30,
    "min_pr_charge": 1,
    "max_pr_charge": 4,
    "min_pr_mz": 300,
    "max_pr_mz": 1800,
}
_DEFAULT_DIGESTION = Digestion()


def _producer(*args: str | Path) -> str:
    # Use this environment even when the caller's PATH contains another protein-fasta.
    result = subprocess.run(  # noqa: S603 - fixed executable and argument vector, no shell
        [sys.executable, "-m", "protein_fasta.cli", *args],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        msg = f"protein-fasta failed: {result.stderr.strip()}"
        raise ValueError(msg)
    return result.stdout


Engine = Literal["diann", "mumdia", "pioneer"]
Format = Literal["parquet", "diann", "mumdia", "pioneer"]
WRITERS = {"diann": Diann, "mumdia": MuMDIA, "pioneer": Pioneer}
NATIVE_RANKING_GRID = (20.0, 26.0, 35.0, 41.0)


def _available(path: Path) -> None:
    if path.exists() or path.is_symlink():
        msg = f"output already exists: {path}"
        raise FileExistsError(msg)


def _set_energy(
    cfg: PredictionConfig, model: str, nce: float | None, limits: dict[str, Any]
) -> None:
    e = cfg.collision_energy
    if nce is not None:
        cfg.instrument.nce = nce
    if cfg.library.fast or e.mode == "fixed" or not limits["nce"]:
        cfg.collision_energy = CollisionEnergy(mode="fixed", nce=cfg.instrument.nce)
    else:
        if model != "altimeter":
            grid = e.fit_grid(model)
            if (grid[0], grid[-1]) != (20, 41):
                msg = "library fit grid must span NCE 20 to 41 for the shared Altimeter basis"
                raise ValueError(msg)
            fitter(tuple(grid))
        else:
            # A native curve has no fitting points. Include the reference in the ranking interval.
            grid = sorted({*(e.grid or NATIVE_RANKING_GRID), cfg.instrument.nce})
        cfg.collision_energy = CollisionEnergy(
            mode="spline",
            grid=grid,
            reference_nce=cfg.instrument.nce,
            ranking=e.ranking if "pioneer" in cfg.library.prepare_for else "reference",
        )


def _fragment_defaults(selected: Fragments, max_z: int) -> Fragments:
    """Fill every limit left empty. A partial section must not disable the others."""
    defaults = preset("orbitrap").fragments.model_dump()
    defaults["charges"] = list(range(1, min(2, max_z) + 1))
    chosen = {k: v for k, v in selected.model_dump().items() if v is not None}
    return Fragments.model_validate({**defaults, **chosen})


def _fragment_window(cfg: PredictionConfig, low: float | None, high: float | None) -> None:
    if low is not None:
        cfg.fragments.min_mz = low
    if high is not None:
        cfg.fragments.max_mz = high


def _resolve(  # noqa: PLR0913, PLR0917 - keep existing CLI or adapter parameters
    config: Path | PredictionConfig | None,
    engine: Format,
    fast: bool,
    ms2_model: str | None,
    nce: float | None,
    prepare_for: list[Engine] | None,
    min_fr_mz: float | None,
    max_fr_mz: float | None,
) -> PredictionConfig:
    if isinstance(config, PredictionConfig):
        cfg = config.model_copy(deep=True)
    else:
        cfg = load_config(config.read_text(encoding="utf-8")) if config else PredictionConfig()
    if not cfg.predictors.rt or not cfg.predictors.ms2:
        msg = "a spectral library requires both RT and MS2 models"
        raise ValueError(msg)
    if ms2_model is not None:
        cfg.predictors.ms2.model = ms2_model
    model = cfg.predictors.ms2.model
    limits = capabilities(model, "ms2", cfg.instrument.name)
    if nce is not None and not limits["nce"]:
        msg = f"{model} has a fixed energy. Omit --nce"
        raise ValueError(msg)
    cfg.fragments = _fragment_defaults(cfg.fragments, limits["max_z"])
    _fragment_window(cfg, min_fr_mz, max_fr_mz)
    cfg.library.fast = fast or cfg.library.fast
    requested: list[Engine] = prepare_for or cfg.library.prepare_for
    if cfg.library.fast and (
        engine == "parquet" or set(requested) - {engine} or cfg.collision_energy.grid
    ):
        msg = "--fast requires one engine output without a fit grid or extra decoys"
        raise ValueError(msg)
    if engine != "parquet" and engine not in requested:
        requested = [*requested, engine]
    cfg.library.prepare_for = requested or ["diann"]
    _set_energy(cfg, model, nce, limits)
    if engine != "parquet":
        WRITERS[engine]().configure(cfg)
    if set(cfg.fragments.ion_types or []) - {"b", "y"}:
        msg = "library writers support only b/y ions"
        raise ValueError(msg)
    # A broad shared digest can exceed an individual model's supported lengths.
    low, high, charges = export_selection.model_limits(cfg)
    cfg.peptides.min_length = cfg.peptides.min_length or low
    cfg.peptides.max_length = cfg.peptides.max_length or high
    cfg.precursors.charges = cfg.precursors.charges or charges
    return PredictionConfig.model_validate(cfg.model_dump())


def _validate_rows(rows: pl.DataFrame, cfg: PredictionConfig) -> None:
    if rows.is_empty():
        msg = "no complete precursor groups for export"
        raise ValueError(msg)
    if rows["id"].n_unique() != len(rows) or any(rows.null_count().row(0)):
        msg = "empty values or duplicate precursor IDs"
        raise ValueError(msg)
    if not rows["rt"].is_finite().all():
        msg = "invalid retention times"
        raise ValueError(msg)
    if cfg.predictors.im and any(
        not rows[key].is_finite().all() or (rows[key] <= 0).any() for key in ("ccs", "predicted_im")
    ):
        msg = "invalid mobility"
        raise ValueError(msg)


def _write_engine(
    source: Spectra,
    engine: Engine,
    dest: Path,
    cfg: PredictionConfig,
    stage: Path,
    origin: Path | None,
    limits: export_selection.Limits | None = None,
) -> dict[str, Any]:
    writer = WRITERS[engine]()
    writer.configure(cfg)
    meta = source.meta
    if engine != "diann" and engine not in meta["prepared_for"]:
        msg = f"missing {engine} decoys: rebuild with --prepare-for {engine}"
        raise ValueError(msg)
    rows = source.ions.filter(pl.col("role").is_in(["target", engine]))
    selection = None
    if limits is not None:
        rows, selection = export_selection.select(rows, cfg, meta["digest"]["request"], limits)
    if engine != "diann":
        rows = rows.filter(pl.len().over("pair") == PAIR_SIZE)
    _validate_rows(rows, cfg)
    request = stage / "selected-ions.parquet"
    rows.with_columns((pl.col("role") != "target").alias("decoy")).write_parquet(request)
    selected = selection["selected_targets"] if selection else meta["targets"]
    unpairable = selected - rows.height // 2 if engine != "diann" else 0
    del rows
    output = stage / "projected.parquet"
    _producer("convert-precursors", request, "--format", engine, "--out", output)
    projected = pl.read_parquet(output, glob=False)
    nce = cfg.instrument.nce
    area = (
        writer.retain_splines
        and cfg.collision_energy.ranking == "area"
        and meta["collision_energy"]["kind"] != "fixed"
    )
    info = dict(meta["collision_energy"], ranking="area" if area else "reference")
    detail = {k: v for k, v in meta.items() if k not in {"files", "library_version"}}
    detail.update(
        format=engine,
        settings=cfg.model_dump(exclude={"output"}),
        collision_energy=info,
        normalization="base peak per retained precursor",
        unpairable_targets=unpairable,
    )
    if selection is not None:
        detail["export_selection"] = selection
    if origin is not None:
        detail.update(library=str(origin), library_sha256=checksum(origin / "manifest.json"))
    peaks = source.selected(projected, cfg.fragments, nce, area=area)
    pending = stage / "output"
    start = perf_counter()
    compact = meta.get("library_version") == VERSION
    if compact and engine == "diann":
        peaks = original_order(source.dataset, peaks, stage / "diann-selected.parquet")
    use_ordered = compact and engine == "mumdia"
    if not (use_ordered and ordered(source, projected, cfg.fragments, nce, pending, detail)):
        writer.write(source.dataset, projected, peaks, pending, detail)
    detail.setdefault("export_seconds", perf_counter() - start)
    publish(pending, dest)
    return detail


def repack(*, lib: Path, out_lib: Path) -> dict[str, Any]:
    """Convert a saved version 1 library offline, preserving all predictions."""
    _available(out_lib)
    if out_lib.resolve().is_relative_to(lib.resolve()):
        msg = "repack outside the read-only source library"
        raise ValueError(msg)
    source = Spectra.read(lib)
    if source.meta["library_version"] != 1:
        msg = "expected a version 1 library"
        raise ValueError(msg)
    source.batches = _scan(lib / "fragments.parquet", packing=True)
    source.meta["repacked_from"] = checksum(lib / "manifest.json")
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_lib.parent) as tmp:
        pending = Path(tmp) / "library"
        source.save(pending)
        Spectra.read(pending)
        publish(pending, out_lib)
    return source.meta


def export(  # noqa: PLR0913 - keep existing CLI or adapter parameters
    *,
    lib: Path,
    format: Engine,
    out_lib: Path,
    nce: float | None = None,
    min_pep_len: int | None = None,
    max_pep_len: int | None = None,
    min_pr_charge: int | None = None,
    max_pr_charge: int | None = None,
    min_pr_mz: float | None = None,
    max_pr_mz: float | None = None,
    min_fr_mz: float | None = None,
    max_fr_mz: float | None = None,
    top_n: int | None = None,
    min_fragments: int | None = None,
    min_relative_intensity: float | None = None,
) -> dict[str, Any]:
    """Export saved predictions offline. Omitted precursor limits inherit saved coverage.

    Args:
        lib: Reusable prediction directory.
        format: DIA-NN, MuMDIA or Pioneer.
        out_lib: New destination outside the prediction directory.
        nce: Collision energy within the saved domain.
        min_pep_len: Minimum unmodified residue count, inclusive.
        max_pep_len: Maximum unmodified residue count, inclusive.
        min_pr_charge: Minimum target precursor charge, inclusive.
        max_pr_charge: Maximum target precursor charge, inclusive.
        min_pr_mz: Minimum target precursor m/z, inclusive.
        max_pr_mz: Maximum target precursor m/z, inclusive.
        min_fr_mz: Minimum fragment m/z.
        max_fr_mz: Maximum fragment m/z.
        top_n: Maximum fragments per precursor.
        min_fragments: Minimum surviving fragments per precursor.
        min_relative_intensity: Minimum score relative to the strongest fragment.
    """
    limits = export_selection.Limits(
        min_pep_len=min_pep_len,
        max_pep_len=max_pep_len,
        min_pr_charge=min_pr_charge,
        max_pr_charge=max_pr_charge,
        min_pr_mz=min_pr_mz,
        max_pr_mz=max_pr_mz,
    )
    WRITERS[format]().validate(out_lib)
    _available(out_lib)
    if out_lib.resolve().is_relative_to(lib.resolve()):
        msg = "export outside the read-only source library"
        raise ValueError(msg)
    try:
        source = Spectra.read(lib)
        cfg = PredictionConfig.model_validate(source.meta["settings"])
        changes = {
            "min_mz": min_fr_mz,
            "max_mz": max_fr_mz,
            "top_n": top_n,
            "min_fragments": min_fragments,
            "min_relative_intensity": min_relative_intensity,
        }
        cfg.fragments = cfg.fragments.model_copy(
            update={k: v for k, v in changes.items() if v is not None}
        )
        if nce is not None:
            check_nce(nce)
            energy = source.meta["collision_energy"]
            if energy["kind"] == "fixed" and energy["nce"] is None:
                msg = f"{source.meta['models']['ms2']} has a fixed energy. Omit --nce"
                raise ValueError(msg)
            cfg.instrument.nce = nce
            e = cfg.collision_energy
            if e.mode == "spline":
                e.reference_nce = nce
                if source.meta["collision_energy"]["kind"] == "native":
                    e.grid = sorted({*e.energies, nce})
            else:
                e.nce = nce
        cfg = PredictionConfig.model_validate(cfg.model_dump())
        out_lib.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out_lib.parent) as tmp:
            report = _write_engine(source, format, out_lib, cfg, Path(tmp), lib, limits)
    except (KeyError, IndexError, TypeError, pl.exceptions.PolarsError) as exc:
        msg = f"invalid spectral library: {exc}"
        raise ValueError(msg) from exc
    return {"out_lib": str(out_lib), **report}


def _digest_arguments(fasta: list[Path], digestion: Digestion) -> list[str]:
    for path in fasta:
        if not path.is_file():
            msg = f"FASTA not found: {path}"
            raise FileNotFoundError(msg)
    sources = [value for path in fasta for value in ("--fasta", str(path))]
    return ["precursors", *sources, *(digestion.arguments() if fasta else [])]


def _problems(
    cfg: PredictionConfig, digest: dict[str, Any], model_dir: Path | None, outputs: list[Path]
) -> list[str]:
    """Collect everything that would stop the same command without --dry-run."""
    found = chemistry.problems(cfg, digest)
    for name in cfg.predictors.enabled().values():
        try:
            registry.verify(name, model_dir)
        except (OSError, ImportError, ValueError) as error:
            found.append(str(error))
    found.extend(
        f"output already exists: {path}" for path in dict.fromkeys(outputs) if path.exists()
    )
    return found


def _dry_run(
    args: list[str],
    cfg: PredictionConfig,
    directory: Path | None,
    model_dir: Path | None,
    outputs: list[Path],
) -> dict[str, Any]:
    data = prepared.digest(directory) if directory else json.loads(_producer(*args, "--dry-run"))
    grid = cfg.collision_energy.grid
    model = cfg.predictors.enabled()["ms2"]
    return {
        **data,
        "library": cfg.library.model_dump(),
        "models": cfg.predictors.enabled(),
        **allocation.resources(cfg, data["counts"]["precursors"]),
        "nce": cfg.instrument.nce,
        "fit_grid": grid if model != "altimeter" else None,
        "ms2_evaluations_per_precursor": len(grid) if grid and model != "altimeter" else 1,
        # The digest counts above precede these limits.
        "filters": cfg.model_dump(include={"peptides", "precursors"}),
        "problems": _problems(cfg, data, model_dir, outputs),
    }


def _stored(format: Format, out_lib: Path) -> Path:
    return out_lib if format == "parquet" else Path(str(out_lib) + ".library")


def _prepare_destination(format: Format, out_lib: Path, fast: bool) -> Path:
    if format != "parquet":
        WRITERS[format]().validate(out_lib)
    _available(out_lib)
    stored = _stored(format, out_lib)
    if not fast:
        _available(stored)
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    return stored


def _build(  # noqa: PLR0913, PLR0917
    cfg: PredictionConfig,
    args: list[str],
    model_dir: Path | None,
    stage: Path,
    stored: Path,
    resume: bool,
    directory: Path | None,
    cache: Path | None,
) -> Spectra:
    with nullcontext(stage) if cfg.library.fast else checkpoint.workspace(stored, resume) as root:
        dataset = directory or root / "dataset"
        if directory:
            digest = prepared.digest(directory)
        elif resume:
            digest = prepared.digest(dataset)
            if json.loads((root / "arguments.json").read_text()) != args:
                msg = "workspace does not match digestion arguments"
                raise ValueError(msg)
        else:
            digest = json.loads(_producer(*args, "--out", dataset))
            prepared.receipt(dataset)
            artifacts.write(root / "arguments.json", args)
        if not digest["counts"]["precursors"]:
            msg = "FASTA selection yielded no precursors"
            raise ValueError(msg)
        chemistry.check(cfg, digest)
        source = generate(dataset, digest, cfg, model_dir, root, resume, cache)
        fragments = root / "predicted.parquet"
        if cfg.library.fast:
            source.batches = _scan(fragments)
            return source
        progress = artifacts.Progress(root, "publication", 1, 1)
        progress.report(0)
        source.save(stage / "library", root)
        Spectra.read(stage / "library")
        publish(stage / "library", stored)
        progress.report(1, "complete")
    return Spectra.read(stored)


def library(  # noqa: PLR0913 - keep existing CLI or adapter parameters
    *,
    format: Format,
    fasta: list[Path] | None = None,
    digest_dir: Path | None = None,
    shared_cache: Path | None = None,
    out_lib: Path | None = None,
    digestion: Annotated[Digestion, Parameter(name="*")] = _DEFAULT_DIGESTION,
    config: Path | None = None,
    model_dir: Path | None = None,
    ms2_model: str | None = None,
    nce: float | None = None,
    fast: bool = False,
    prepare_for: list[Engine] | None = None,
    min_fr_mz: float | None = None,
    max_fr_mz: float | None = None,
    predictor: bool = True,
    gen_spec_lib: bool = True,
    resume: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Digest FASTA and build reusable predictions or an engine-specific library.

    Args:
        fasta: Protein FASTA. Repeat for multiple files.
        digest_dir: Reuse a verified protein-fasta precursor directory instead of FASTA.
        shared_cache: Share identical target selections and property tables between libraries.
        digestion: Options forwarded to protein-fasta.
        min_fr_mz: Minimum fragment m/z to retain.
        max_fr_mz: Maximum fragment m/z to retain.
        predictor: Accept the DIA-NN predictor switch.
        gen_spec_lib: Accept the DIA-NN library generation switch.
        out_lib: New output path. Engine builds also retain OUT.library unless fast.
        format: DIA-NN, MuMDIA, Pioneer or only the reusable Parquet directory.
        config: JSON prediction and library settings.
        model_dir: Verified local model pack.
        ms2_model: Fragment predictor (default altimeter). See "models list".
        nce: Normalized collision energy for the exported spectrum (default 30).
        fast: Direct single-energy build. Skip intermediate persistence.
        prepare_for: Also prepare this engine's decoys. Repeat for multiple engines.
        resume: Reuse complete predictions from an interrupted persistent build.
        dry_run: Report settings, digest counts and problems. Exit 2 if the build would fail.
    """
    if not predictor or not gen_spec_lib:
        msg = "library requires prediction and spectral-library generation"
        raise ValueError(msg)
    cfg = _resolve(config, format, fast, ms2_model, nce, prepare_for, min_fr_mz, max_fr_mz)
    if bool(fasta) == bool(digest_dir) or (digest_dir and digestion != _DEFAULT_DIGESTION):
        msg = "supply either --fasta with digestion options or --digest-dir alone"
        raise ValueError(msg)
    args = _digest_arguments(fasta or [], digestion)
    if resume and cfg.library.fast:
        msg = "--resume requires a persistent library"
        raise ValueError(msg)
    if dry_run:
        outputs = [] if out_lib is None else [out_lib, _stored(format, out_lib)]
        return _dry_run(args, cfg, digest_dir, model_dir, outputs)
    if out_lib is None:
        msg = "--out-lib is required"
        raise ValueError(msg)
    stored = _prepare_destination(format, out_lib, cfg.library.fast)
    with (
        TemporaryDirectory(dir=out_lib.parent) as temp,
        redirect_stdout(sys.stderr),
    ):
        stage = Path(temp)
        source = _build(cfg, args, model_dir, stage, stored, resume, digest_dir, shared_cache)
        report = source.meta
        if format != "parquet":
            try:
                report = _write_engine(
                    source, format, out_lib, cfg, stage, None if cfg.library.fast else stored
                )
            except Exception:
                if not cfg.library.fast:
                    logger.warning(
                        "Reusable library preserved at {}. Retry with export --lib {}.",
                        stored,
                        stored,
                    )
                raise
    return {"out_lib": str(out_lib), **report}
