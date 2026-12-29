# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Prepare target and decoy identities once, then predict complete Polars batches."""

from __future__ import annotations

import json
import shutil
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import (  # pyright: ignore[reportPrivateUsage]
    _adapter,  # pyright: ignore[reportPrivateUsage]
    artifacts,
    ce,
    checkpoint,
    compact,
    core,
    prepared,
    properties,
)
from .energy import NATIVE_KNOTS, EnergyPredictor
from .mumdia import MuMDIA
from .parallelism import apply_torch_threads, thread_scope
from .pioneer import Pioneer
from .registry import MODELS, verify
from .spectral import Spectra, candidates, checksum
from .torch_models import Altimeter, UniSpec

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from .config import PredictionConfig

PAIRS = {"mumdia": MuMDIA, "pioneer": Pioneer}


def identities(targets: pl.DataFrame, prepare: Sequence[str], stage: Path) -> pl.DataFrame:
    """Separate writer membership from prediction identity. Share equivalent decoy spectra."""
    rows = targets.select(
        pl.col("id").alias("pair"), "peptidoform", "form_id", "charge", "precursor_mz"
    )
    groups = [rows.with_columns(pl.lit("target").alias("role"))]
    for key, writer in PAIRS.items():
        if key in prepare:
            partners = writer().partners(targets, stage)
            groups.append(partners.with_columns(pl.lit(key).alias("role")))
    return (
        pl.concat(groups)
        .with_row_index("id")
        .with_columns(pl.col("id").cast(pl.Int64))
        .with_columns(pl.col("id").min().over("peptidoform", "charge").alias("spectrum_id"))
    )


def _batches(
    frame: pl.DataFrame,
    adapter: Any,
    size: int,
    path: Path,
    policy: str,
    threads: int,
) -> Iterator[pa.Table]:
    """Keep one runtime open and materialize Python rows only for the current batch."""
    inputs = ce.ordered(frame, adapter, policy).select("id", "peptidoform", *adapter.fields)
    with thread_scope(threads), adapter.open(path) as infer:
        apply_torch_threads(threads)
        for chunk in inputs.iter_slices(size):
            batch = chunk.to_arrow()
            rows, peptides = core.validate(batch, adapter, size)
            yield adapter.predict(infer, peptides, rows, batch["id"])


def _model(cfg: PredictionConfig) -> EnergyPredictor:
    raw = _adapter("ms2", cfg.predictors.enabled()["ms2"])
    if isinstance(raw, (Altimeter, UniSpec)):
        raw.peak_limit = None
    if isinstance(raw, UniSpec) and cfg.fragments.neutral_losses == [] and cfg.library.fast:
        raw.intact_by = True
    return EnergyPredictor(raw, cfg.collision_energy)


def _metadata(
    cfg: PredictionConfig,
    digest: dict[str, Any],
    request: dict[str, Any],
    weights: dict[str, Any],
    ms2: EnergyPredictor,
    *,
    include_rt: bool = True,
) -> dict[str, Any]:
    tasks = cfg.predictors.enabled()
    source = None
    if include_rt and cfg.predictors.rt and cfg.predictors.rt.calibration:
        source = pq.ParquetFile(Path(cfg.predictors.rt.calibration).expanduser()).read()
    rt_scale = _adapter("rt", tasks["rt"], source).metadata["scale"] if include_rt else None
    energy = dict(ms2.info)
    if energy["kind"] == "fixed":
        energy["nce"] = cfg.instrument.nce if "nce" in ms2.adapter.fields else None
    else:
        energy["knots"] = NATIVE_KNOTS.astype(np.float32).tolist()
        energy["grid"] = list(cfg.collision_energy.energies)
    return {
        "version": version("peptide-predictors"),
        "protein_fasta_version": version("protein-fasta"),
        "digest": digest,
        "settings": request["settings"],
        "prepared_for": cfg.library.prepare_for,
        "models": tasks,
        **{k: request[k] for k in ("threads", "batch_sizes", "schedule", "ce_threads")},
        "timings": {},
        "model_versions": {k: MODELS[v]["version"] for k, v in tasks.items()},
        "weights": weights,
        "calibration_sha256": request["calibration"],
        "collision_energy": energy,
        "rt_scale": rt_scale,
        "mobility": "1/K0" if cfg.predictors.im else "absent",
        "normalization": "native before engine selection",
        "candidate_ions": "b/y, intact or H2O/NH3 loss",
        "ms2_evaluations_per_precursor": len(energy["grid"]) if energy["kind"] == "fitted" else 1,
    }


def _pairs(pool: checkpoint.Workers, cfg: PredictionConfig, targets: pl.DataFrame) -> pl.DataFrame:
    root = pool.root
    token = checksum(root / "manifest.json")
    path = root / "pairs.parquet"
    progress = artifacts.Progress(root, "pairing", pool.schedule["layout"], len(targets))
    progress.report(0)
    if artifacts.verified(root, "pairs", token):
        ions = pl.read_parquet(path, glob=False)
    else:
        ions = identities(targets, cfg.library.prepare_for, root)
        ions.write_parquet(path)
        artifacts.complete(root, "pairs", token)
    progress.report(len(targets), "complete")
    pool.meta["decoys"] = len(ions) - len(targets)
    pool.meta["unique_spectra"] = ions["spectrum_id"].n_unique()
    return ions


def _single(
    pool: checkpoint.Workers, unique: pl.DataFrame, model: EnergyPredictor
) -> Iterator[pl.DataFrame]:
    meta = pool.meta
    progress = artifacts.Progress(pool.root, "ms2", meta["threads"]["ms2"], len(unique))
    progress.report(0, "loading model")
    done = 0
    for result in _batches(
        unique,
        model,
        meta["batch_sizes"]["ms2"],
        pool.paths["ms2"],
        meta["settings"]["runtime"]["sort_by_length"],
        progress.threads,
    ):
        frame = cast("pl.DataFrame", pl.from_arrow(result))
        if (
            "knots" in frame
            and not (frame["knots"].to_numpy() == np.array(meta["collision_energy"]["knots"])).all()
        ):
            msg = "expected shared native Altimeter knots"
            raise ValueError(msg)
        retained = candidates(frame)
        excluded = meta["excluded"]
        excluded["unsupported_ions"] = (
            excluded.get("unsupported_ions", 0) + len(frame) - len(retained)
        )
        done += frame["id"].n_unique()
        progress.report(done)
        yield retained
    progress.report(done, "complete")


def _resume_layout(root: Path, meta: dict[str, Any]) -> list[int]:
    if not (root / "layout.json").exists():
        for path in root.glob("block-*"):
            shutil.rmtree(path)
        return []
    layout = ce.check_layout(root)
    meta["ce_blocks"] = layout["blocks"]
    meta["excluded"] = layout["excluded"]
    return [i for i in range(len(meta["ce_threads"])) if ce.valid(root, i, meta)]


def _fit_inputs(pool: checkpoint.Workers, unique: pl.DataFrame, model: EnergyPredictor) -> None:
    meta, root = pool.meta, pool.root
    if "ce_blocks" not in meta:
        ordered = ce.ordered(unique, model, meta["settings"]["runtime"]["sort_by_length"])
        ce.prepare(
            root,
            ordered.select("id", "peptidoform", *model.fields),
            model,
            meta,
            dispatch=lambda: pool.dispatch(pool.schedule["layout"]),
        )
        ce.check_layout(root)
    pool.wait(energies=True)
    invalid = [i for i in range(len(meta["ce_threads"])) if not ce.valid(root, i, meta)]
    if invalid:
        pool.wait()
        msg = f"CE workers {invalid} failed verification. See {root}/ce-*/worker.log"
        raise ValueError(msg)
    meta["timings"]["ce_seconds"] = [
        json.loads((root / f"ce-{i:02d}" / "complete.json").read_text())["seconds"]
        for i in range(len(meta["ce_threads"]))
    ]


def _fragments(
    pool: checkpoint.Workers, source: Spectra, model: EnergyPredictor, *, defer_fit: bool
) -> None:
    meta, root = pool.meta, pool.root
    cfg = meta["settings"]["instrument"]
    unique = source.ions.filter(pl.col("id") == pl.col("spectrum_id")).with_columns(
        pl.lit(cfg["name"]).alias("instrument"),
        pl.lit(cfg["fragmentation"]).alias("fragmentation"),
        pl.lit(cfg["nce"]).alias("nce"),
    )
    hashes = [checksum(root / "manifest.json"), checksum(root / "pairs.parquet")]
    if meta["ce_threads"]:
        _fit_inputs(pool, unique, model)
        if defer_fit:
            return
        hashes.extend(
            checksum(root / f"ce-{i:02d}" / "complete.json") for i in range(len(meta["ce_threads"]))
        )
    token = artifacts.key(hashes)
    prior = artifacts.verified(root, "predicted", token)
    if prior and any(
        not (root / name).is_file() or checksum(root / name) != digest
        for name, digest in prior["files"].items()
    ):
        prior = None
    if prior:
        meta["timings"].update(prior["timings"])
        meta["excluded"] = prior["excluded"]
        meta.pop("ce_blocks", None)
        return
    source.batches = ce.merge(root, meta) if meta["ce_threads"] else _single(pool, unique, model)
    if not defer_fit and meta["settings"]["library"]["fast"]:
        source.write_fragments(root / "predicted.parquet")
        return
    save_fragments(source, root)
    artifacts.complete(
        root,
        "predicted",
        token,
        files={name: checksum(root / name) for name in compact.files(meta)},
        excluded=meta["excluded"],
        timings={
            k: v
            for k, v in meta["timings"].items()
            if k in ("fit_seconds", "merge_and_save_seconds")
        },
    )


def save_fragments(source: Spectra, root: Path) -> None:
    """Check identities, coverage and values before publishing a fragment table."""
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=root) as tmp:
        compact.pack(Path(tmp), source.ions, source.checked(), source.meta)
        for name in compact.files(source.meta):
            (Path(tmp) / name).replace(root / name)


def _execute(
    pool: checkpoint.Workers,
    dataset: Path,
    cfg: PredictionConfig,
    targets: pl.DataFrame,
    model: EnergyPredictor,
    *,
    staged: bool = False,
) -> Spectra:
    root, meta = pool.root, pool.meta
    start = perf_counter()
    (root / "cancelled.json").unlink(missing_ok=True)
    if not staged:
        properties.enqueue(pool)
    if meta["ce_threads"]:
        reused = _resume_layout(root, meta)
        meta["reused_ce_indices"] = reused
        for i, width in enumerate(meta["ce_threads"]):
            if i not in reused:
                pool.queue(f"ce-{i:02d}", width)
        pool.dispatch(pool.schedule["layout"])
    else:
        pool.dispatch(max(meta["threads"]["ms2"], pool.schedule["layout"]), models=1)
    ions = _pairs(pool, cfg, targets)
    source = Spectra(dataset, ions, (), meta)
    meta["timings"]["preparation_seconds"] = perf_counter() - start
    _fragments(pool, source, model, defer_fit=staged)
    pool.wait()
    meta["timings"]["worker_wall_seconds"] = perf_counter() - start
    if staged:
        return source
    progress = artifacts.Progress(root, "assembly", pool.schedule["layout"], len(ions))
    progress.report(0)
    source.ions = properties.attach(pool, ions)
    progress.report(len(ions), "complete")
    meta["progress"] = {
        p.name.split(".")[0]: json.loads(p.read_text()) for p in root.glob("*.progress.json")
    }
    return source


def generate(
    dataset: Path,
    digest: dict[str, Any],
    cfg: PredictionConfig,
    model_dir: Path | None,
    root: Path,
    resume: bool = False,
    cache: Path | None = None,
) -> Spectra:
    """Start independent property workers before pairing, layout and fragment prediction."""
    request = checkpoint.request(cfg, digest)
    request["cache"] = str(cache.resolve()) if cache else None
    verified = {task: verify(name, model_dir) for task, name in cfg.predictors.enabled().items()}
    weights = {task: item[1] for task, item in verified.items()}
    model = _model(cfg)
    if resume:
        meta = checkpoint.restore(root, request, weights)
        targets = pl.read_parquet(root / "targets.parquet", glob=False)
    else:
        targets, excluded = prepared.targets(root, dataset, cfg, request, cache)
        meta = _metadata(cfg, digest, request, weights, model)
        meta.update(targets=len(targets), excluded=excluded)
        checkpoint.seal(root, request, meta)
    pool = checkpoint.Workers(root, meta, {task: item[0] for task, item in verified.items()})
    with pool.running():
        return _execute(pool, dataset, cfg, targets, model)
