"""Persistent library stages. Only prediction commands verify or load model weights."""

# Internal orchestration reuses the same configuration and execution helpers as library.
# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Any

import polars as pl

from . import artifacts, ce, checkpoint, chemistry, compact, generation, properties
from . import prepared as inputs
from .artifacts import checksum
from .config import PredictionConfig, capabilities, load_config
from .library import Engine, _available, _resolve, _set_energy
from .registry import MODELS
from .spectral import ORIGINS, Spectra, publish

if TYPE_CHECKING:
    from collections.abc import Generator

VERSION = 2
Record = dict[str, Any]


def _read(root: Path, task: str, selection: str | None = None) -> Record:
    record: Record = json.loads((root / "stage.json").read_text())
    seal = record.pop("sha256", None)
    if (
        record.get("version") != VERSION
        or record.get("task") != task
        or artifacts.key(record) != seal
        or (selection is not None and selection != record["selection"])
    ):
        msg = f"incompatible or damaged {task} stage: {root}"
        raise ValueError(msg)
    for name, value in record["files"].items():
        if checksum(root / name) != value:
            msg = f"{task} checksum mismatch: {name}"
            raise ValueError(msg)
    return record


@contextmanager
def _stage(out: Path, task: str, *, resume: bool = False) -> Generator[Record]:
    """Only a closed and sealed stage is consumable. Retain incomplete MS2 checkpoints."""
    start = perf_counter()
    if resume and (out.is_symlink() or not (out / "manifest.json").is_file()):
        msg = "missing or unsafe MS2 checkpoint"
        raise ValueError(msg)
    out.mkdir(parents=True, exist_ok=resume)
    with artifacts.locked(out), redirect_stdout(sys.stderr):
        if (out / "stage.json").exists():
            msg = f"already completed: {out}"
            raise FileExistsError(msg)
        record: Record = {"version": VERSION, "task": task}
        yield record
        record["seconds"] = perf_counter() - start
        record["progress"] = {
            p.name.split(".")[0]: json.loads(p.read_text()) for p in out.glob("*.progress.json")
        }
        artifacts.write(out / "stage.json", {**record, "sha256": artifacts.key(record)})


def prepare(
    *,
    digest_dir: Path,
    out: Path,
    config: Path | None = None,
    ms2_model: str | None = None,
    prepare_for: list[Engine] | None = None,
    shared_cache: Path | None = None,
) -> Record:
    """Select targets from a protein-fasta digest and retain their origin mappings."""
    original = load_config(config.read_text(encoding="utf-8")) if config else PredictionConfig()
    cfg = _resolve(original, "parquet", False, ms2_model, None, prepare_for, None, None)
    digest = inputs.digest(digest_dir, raw=True)
    chemistry.check(cfg, digest)
    plan = checkpoint.request(cfg, digest, include_rt=False)
    with _stage(out, "prepared") as record:
        targets, excluded = inputs.targets(out, digest_dir, cfg, plan, shared_cache)
        for name in ORIGINS:
            artifacts.link(digest_dir / name, out / name)
        files = {k: checksum(out / k) for k in (*ORIGINS, "targets.parquet")}
        record.update(
            selection=files["targets.parquet"],
            files=files,
            targets=len(targets),
            excluded=excluded,
            digest=digest,
            plan=plan,
            overrides=original.model_dump(mode="json", exclude_unset=True),
        )
    return record


def _config(
    source: Record, task: str, model: str | None, batch_size: int | None
) -> PredictionConfig:
    cfg = PredictionConfig.model_validate(source["plan"]["settings"])
    predictor = getattr(cfg.predictors, task)
    if predictor is None:
        msg = f"{task} is disabled in this selection"
        raise ValueError(msg)
    if model and model != predictor.model:
        if task == "ms2":
            # Reapply the user's settings, never a different model's inferred grid or charges.
            original = PredictionConfig.model_validate(source["overrides"])
            cfg = _resolve(
                original, "parquet", False, model, None, cfg.library.prepare_for, None, None
            )
        else:
            predictor.model = model
    if batch_size is not None:
        cfg.runtime.batch_size = batch_size
    return PredictionConfig.model_validate(cfg.model_dump())


def predict_property(
    task: str,
    source: Path,
    out: Path,
    model: str | None,
    model_dir: Path | None,
    batch_size: int | None,
    calibration: Path | None = None,
) -> Record:
    """Stream one target property with task-specific provenance and optional sharing."""
    record = _read(source, "prepared")
    cfg = _config(record, task, model, batch_size)
    if calibration and cfg.predictors.rt:
        cfg.predictors.rt.calibration = str(calibration)
        cfg = PredictionConfig.model_validate(cfg.model_dump())
    name = cfg.predictors.enabled()[task]
    path, weights = generation.verify(name, model_dir)
    plan = checkpoint.request(cfg, record["digest"], include_rt=task == "rt")
    meta: Record = {
        "settings": plan["settings"],
        "models": {task: name},
        "weights": {task: weights},
        "targets": record["targets"],
        "threads": plan["threads"],
        "batch_sizes": plan["batch_sizes"],
        "calibration_sha256": plan["calibration"],
    }
    with _stage(out, task) as result:
        progress = artifacts.Progress(out, task, meta["threads"][task], meta["targets"])
        progress.report(0, "loading model")
        scale = properties.predict(out, task, path, meta, progress, source=source)
        progress.report(meta["targets"], "complete")
        file = f"{task}.parquet"
        result.update(
            selection=record["selection"],
            files={file: checksum(out / file)},
            meta=meta,
            model_version=MODELS[name]["version"],
            units=scale,
            code=plan["code"],
        )
    return result


def _sample(
    source: Record,
    layout: Path,
    out: Path,
    nce: float,
    replace: float | None,
    model_dir: Path | None,
    model: str | None,
) -> Record:
    raw = _read(layout, "samples", source["selection"])
    meta = raw["meta"]
    name = meta["models"]["ms2"]
    path, weights = generation.verify(name, model_dir)
    cfg = PredictionConfig.model_validate(meta["settings"])
    revision = checkpoint.request(cfg, source["digest"], include_rt=False)["code"]
    if (model and model != name) or weights != meta["weights"]["ms2"] or revision != raw["code"]:
        msg = "replacement MS2 model, weights or code do not match the layout"
        raise ValueError(msg)
    grid = meta["collision_energy"]["grid"]
    index = grid.index(replace if replace is not None else nce)
    grid[index] = nce
    _validate_grid(meta, grid)
    ce.check_layout(layout)
    with _stage(out, "sample") as result:
        ce.worker(layout, path, index, replacement=(out, nce))
        result.update(
            selection=raw["selection"],
            index=index,
            nce=nce,
            files={k: checksum(out / k) for k in ("complete.json", "intensities.parquet")},
        )
    return result


def ms2(  # noqa: PLR0913 - shared prepared CLI arguments
    source: Path,
    out: Path,
    model: str | None,
    model_dir: Path | None,
    batch_size: int | None,
    *,
    resume: bool,
    layout: Path | None,
    nce: float | None,
    replace_nce: float | None,
) -> Record:
    """Produce native or fixed fragments, a sampled layout, or one replacement energy."""
    record = _read(source, "prepared")
    if layout and nce is not None:
        if resume or batch_size is not None:
            msg = "single energies use the layout batch size and a fresh output"
            raise ValueError(msg)
        return _sample(record, layout, out, nce, replace_nce, model_dir, model)
    if layout or nce is not None or replace_nce is not None:
        msg = "use --layout and --nce together for a single energy"
        raise ValueError(msg)
    cfg = _config(record, "ms2", model, batch_size)
    request = checkpoint.request(cfg, record["digest"], include_rt=False)
    adapter = generation._model(cfg)
    path, weight = generation.verify(adapter.name, model_dir)
    weights = {"ms2": weight}
    fitted = adapter.info["kind"] == "fitted"
    if fitted and not request["ce_threads"]:
        request["ce_threads"] = [1] * len(cfg.collision_energy.energies)
    with _stage(out, "samples" if fitted else "fragments", resume=resume) as result:
        targets = pl.read_parquet(source / "targets.parquet", glob=False)
        if resume:
            meta = checkpoint.restore(out, request, weights)
            if checksum(out / "targets.parquet") != record["selection"]:
                msg = "cannot resume with different selected targets"
                raise ValueError(msg)
        else:
            artifacts.link(source / "targets.parquet", out / "targets.parquet")
            meta = generation._metadata(
                cfg, record["digest"], request, weights, adapter, include_rt=False
            )
            meta.update(targets=len(targets), excluded=record["excluded"])
            checkpoint.seal(out, request, meta)
        pool = checkpoint.Workers(out, meta, {"ms2": path})
        with pool.running():
            generation._execute(pool, source, cfg, targets, adapter, staged=True)
        names = [
            "pairs.parquet",
            "manifest.json",
            *(("layout.json",) if fitted else compact.files(meta)),
        ]
        result.update(
            selection=record["selection"],
            files={k: checksum(out / k) for k in names},
            meta=meta,
            code=request["code"],
            receipts=[
                checksum(out / f"ce-{i:02d}/complete.json") for i in range(len(meta["ce_threads"]))
            ],
        )
    return result


def _validate_grid(meta: Record, grid: list[float]) -> None:
    settings = meta["settings"]
    settings["collision_energy"]["grid"] = grid
    cfg = PredictionConfig.model_validate(settings)
    name = meta["models"]["ms2"]
    _set_energy(cfg, name, None, capabilities(name, "ms2", cfg.instrument.name))


def fit(*, ms2: Path, out: Path, sample: list[Path] | None = None) -> Record:
    """Fit sampled intensities in grid order. Repeat --sample for replacement energies."""
    raw = _read(ms2, "samples")
    meta = raw["meta"]
    layout = ce.check_layout(ms2)
    grid = meta["collision_energy"]["grid"]
    directories = [ms2 / f"ce-{i:02d}" for i in range(len(grid))]
    changed: set[int] = set()
    for folder in sample or []:
        item = _read(folder, "sample", raw["selection"])
        index = item["index"]
        if index in changed or index not in range(len(grid)):
            msg = "duplicate or invalid replacement index"
            raise ValueError(msg)
        changed.add(index)
        grid[index] = item["nce"]
        directories[index] = folder
    _validate_grid(meta, grid)
    meta["ce_blocks"] = layout["blocks"]
    for index, folder in enumerate(directories):
        if not ce.valid(ms2, index, meta, folder) or (
            index not in changed and checksum(folder / "complete.json") != raw["receipts"][index]
        ):
            msg = f"invalid energy at grid index {index}"
            raise ValueError(msg)
    streams = [json.loads((folder / "complete.json").read_text()) for folder in directories]
    meta["timings"]["ce_seconds"] = [item["seconds"] for item in streams]
    with _stage(out, "fragments") as result:
        artifacts.link(ms2 / "pairs.parquet", out / "pairs.parquet")
        ions = pl.read_parquet(out / "pairs.parquet", glob=False)
        batches = ce.merge(ms2, meta, sources=directories, output=out)
        generation.save_fragments(Spectra(ms2, ions, batches, meta), out)
        result.update(
            selection=raw["selection"],
            code=raw["code"],
            meta=meta,
            samples=streams,
            ms2_progress=raw["progress"],
            files={k: checksum(out / k) for k in ("pairs.parquet", *compact.files(meta))},
        )
    return result


def _attach(
    ions: pl.DataFrame, task: str, folder: Path, selection: str, meta: Record
) -> pl.DataFrame:
    prop = _read(folder, task, selection)
    info = prop["meta"]
    meta["stage_inputs"][task] = checksum(folder / "stage.json")
    for key in ("models", "weights", "threads", "batch_sizes"):
        meta[key][task] = info[key][task]
    meta["model_versions"][task] = prop["model_version"]
    meta["settings"]["predictors"][task] = info["settings"]["predictors"][task]
    meta["timings"][task + "_seconds"] = prop["seconds"]
    meta["progress"].update(prop["progress"])
    if task == "rt":
        meta["rt_scale"] = prop["units"]
        meta["calibration_sha256"] = info["calibration_sha256"]
    return properties.join(ions, folder / f"{task}.parquet", task, meta["targets"])


def _check_pairs(ions: pl.DataFrame, prepared: Path) -> None:
    """Check the immutable mapping back to prepared precursors before joining properties."""
    columns = ["pair", "peptidoform", "form_id", "charge", "precursor_mz"]
    targets = pl.read_parquet(
        prepared / "targets.parquet", glob=False, columns=["id", *columns[1:]]
    ).rename({"id": "pair"})
    if ions["id"].n_unique() != len(ions) or not ions.filter(pl.col("role") == "target").select(
        columns
    ).equals(targets):
        msg = "MS2 pairs do not match prepared targets"
        raise ValueError(msg)


def assemble(
    *, prepared: Path, rt: Path, ms2: Path, out_lib: Path, im: Path | None = None
) -> Record:
    """Join validated target properties and finished spectra without model runtimes."""
    _available(out_lib)
    source = _read(prepared, "prepared")
    selection = source["selection"]
    product = _read(ms2, "fragments", selection)
    meta = product["meta"]
    if meta["digest"] != source["digest"] or bool(im) != bool(meta["settings"]["predictors"]["im"]):
        msg = "incompatible digest or mobility inputs"
        raise ValueError(msg)
    meta["stage_inputs"] = {
        "prepared": checksum(prepared / "stage.json"),
        "ms2": checksum(ms2 / "stage.json"),
    }
    meta["progress"] = {**product.get("ms2_progress", {}), **product["progress"]}
    ions = pl.read_parquet(ms2 / "pairs.parquet", glob=False)
    _check_pairs(ions, prepared)
    ions = _attach(ions, "rt", rt, selection, meta)
    if im:
        ions = _attach(ions, "im", im, selection, meta)
    PredictionConfig.model_validate(meta["settings"])
    data = Spectra(prepared, ions, (), meta)
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_lib.parent) as tmp:
        root = Path(tmp)
        progress = artifacts.Progress(root, "assembly", 1, len(ions))
        ids = pl.read_parquet(ms2 / "spectra.parquet", columns=["spectrum_id"], glob=False)[
            "spectrum_id"
        ]
        if not ids.sort().equals(ions["spectrum_id"].unique().sort()):
            msg = "incomplete spectrum index"
            raise ValueError(msg)
        progress.report(len(ions), "complete")
        meta["progress"]["assembly"] = json.loads((root / "assembly.progress.json").read_text())
        data.save(root / "library", ms2)
        Spectra.read(root / "library")
        publish(root / "library", out_lib)
    return meta
