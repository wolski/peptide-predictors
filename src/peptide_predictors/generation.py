# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Prepare target and decoy identities once, then predict complete Polars batches."""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq

from . import _adapter, ce, checkpoint, core  # pyright: ignore[reportPrivateUsage]
from .energy import NATIVE_KNOTS, EnergyPredictor
from .mumdia import MuMDIA
from .parallelism import apply_torch_threads, thread_scope
from .pioneer import Pioneer
from .registry import MODELS, verify
from .spectral import Spectra, candidates, checksum
from .torch_models import Altimeter, UniSpec
from .workflow import select_precursors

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


def _properties(
    ions: pl.DataFrame,
    selected: pl.DataFrame,
    cfg: PredictionConfig,
    rt: Any,
    schedule: dict[str, Any],
    verified: dict[str, tuple[Path, dict[str, str]]],
    timings: dict[str, float],
) -> pl.DataFrame:
    tasks = cfg.predictors.enabled()
    properties = {"rt": rt}
    if "im" in tasks:
        properties["im"] = _adapter("im", tasks["im"])
    for task, adapter in properties.items():
        start = perf_counter()
        size = schedule["batch_sizes"][task]
        batches = _batches(
            selected,
            adapter,
            size,
            verified[task][0],
            cfg.runtime.sort_by_length,
            schedule["threads"][task],
        )
        result = pa.concat_tables(list(batches))
        timings[f"{task}_seconds"] = perf_counter() - start
        cols = ["rt"] if task == "rt" else ["ccs", "predicted_im"]
        values = cast("pl.DataFrame", pl.from_arrow(result.select(["id", *cols]))).rename(
            {"id": "pair"}
        )
        ions = ions.join(values, on="pair", how="left", validate="m:1", maintain_order="left")
    return ions


def generate(
    dataset: Path,
    digest: dict[str, Any],
    cfg: PredictionConfig,
    model_dir: Path | None,
    stage: Path,
) -> Spectra:
    """Prepare precursor metadata in memory and stream the larger MS2 result."""
    table = pq.ParquetFile(dataset / "precursors.parquet").read()
    selected, excluded = select_precursors(table, cfg)
    targets = cast("pl.DataFrame", pl.from_arrow(selected))
    ions = identities(targets, cfg.library.prepare_for, stage)
    tasks = cfg.predictors.enabled()
    schedule = checkpoint.resources(cfg)
    counts = schedule["threads"]
    sizes = schedule["batch_sizes"]
    timings: dict[str, float] = {}
    verified = {k: verify(v, model_dir) for k, v in tasks.items()}
    source = None
    calibration = None
    if cfg.predictors.rt and cfg.predictors.rt.calibration:
        path = Path(cfg.predictors.rt.calibration).expanduser()
        source = pq.ParquetFile(path).read()
        calibration = checksum(path)
    rt = _adapter("rt", tasks["rt"], source)
    raw = _adapter("ms2", tasks["ms2"])
    if isinstance(raw, (Altimeter, UniSpec)):
        raw.peak_limit = None
    if isinstance(raw, UniSpec) and cfg.fragments.neutral_losses == [] and cfg.library.fast:
        raw.intact_by = True
    ms2 = EnergyPredictor(raw, cfg.collision_energy)
    # MS2 adapters take the requested energy separately from identity and mass.
    unique = ions.filter(pl.col("id") == pl.col("spectrum_id")).with_columns(
        pl.lit(cfg.instrument.name).alias("instrument"),
        pl.lit(cfg.instrument.fragmentation).alias("fragmentation"),
        pl.lit(cfg.instrument.nce).alias("nce"),
    )
    ions = _properties(ions, targets, cfg, rt, schedule, verified, timings)
    energy = dict(ms2.info)
    if energy["kind"] == "fixed":
        energy["nce"] = cfg.instrument.nce if "nce" in raw.fields else None
    else:
        energy["knots"] = NATIVE_KNOTS.astype(np.float32).tolist()
        energy["grid"] = list(cfg.collision_energy.energies)
    meta: dict[str, Any] = {
        "version": version("peptide-predictors"),
        "protein_fasta_version": version("protein-fasta"),
        "digest": digest,
        "settings": cfg.model_dump(exclude={"output"}),
        "prepared_for": cfg.library.prepare_for,
        "models": tasks,
        **schedule,
        "timings": timings,
        "model_versions": {k: MODELS[v]["version"] for k, v in tasks.items()},
        "weights": {key: v[1] for key, v in verified.items()},
        "calibration_sha256": calibration,
        "collision_energy": energy,
        "rt_scale": rt.metadata["scale"],
        "mobility": "1/K0" if cfg.predictors.im else "absent",
        "normalization": "native before engine selection",
        "excluded": excluded,
        "candidate_ions": "b/y, intact or H2O/NH3 loss",
        "targets": targets.height,
        "decoys": ions.height - targets.height,
        "unique_spectra": len(unique),
        "ms2_evaluations_per_precursor": len(energy["grid"]) if energy["kind"] == "fitted" else 1,
    }

    if schedule["ce_threads"]:
        ordered = ce.ordered(unique, ms2, cfg.runtime.sort_by_length)
        ce.prepare(stage, ordered.select("id", "peptidoform", *ms2.fields), ms2, meta)
        return Spectra(dataset, ions, (), meta)

    size = sizes["ms2"]

    def batches() -> Iterator[pl.DataFrame]:
        for result in _batches(
            unique, ms2, size, verified["ms2"][0], cfg.runtime.sort_by_length, counts["ms2"]
        ):
            frame = cast("pl.DataFrame", pl.from_arrow(result))
            if (
                "knots" in frame
                and not (frame["knots"].to_numpy() == np.array(energy["knots"])).all()
            ):
                msg = "expected shared native Altimeter knots"
                raise ValueError(msg)
            retained = candidates(frame)
            excluded["unsupported_ions"] = (
                excluded.get("unsupported_ions", 0) + len(frame) - len(retained)
            )
            yield retained

    return Spectra(dataset, ions, batches(), meta)
