"""Offline benchmark of NCE interpolation against direct, held-out predictions on 38."""

# Arrow stubs expose partially typed member signatures.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from peptide_predictors import (
    _adapter,  # pyright: ignore[reportPrivateUsage]
    core,
    evaluate_intensity,
)
from peptide_predictors.config import CollisionEnergy
from peptide_predictors.energy import EnergyPredictor, Fitted, align
from peptide_predictors.registry import MODELS, verify
from peptide_predictors.torch_models import Altimeter, UniSpec

if TYPE_CHECKING:
    from numpy.typing import NDArray

# The historical eight-point comparison requires NCE 29 as its fixed control.
GRID = (20.0, 23.0, 26.0, 29.0, 32.0, 35.0, 38.0, 41.0)
TEST = (21, 24, 27, 30, 33, 36, 39)
REFERENCE = 29
SEED = 1844
MODELS_MS2 = [k for k, v in MODELS.items() if "ms2" in v["tasks"]]
IONS = r"^[by][1-9][0-9]*([+^][1-9][0-9]*)?$"


def sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def sample(root: Path, out: Path, count: int) -> None:
    hashes = dict(
        line.split()[::-1]
        for line in (root / "metadata/precursors.sha256").read_text().splitlines()
    )
    sources = sorted((root / "precursors").glob("part-*.parquet"))
    if len(sources) != 48 or any(hashes[str(f.relative_to(root))] != sha(f) for f in sources):
        msg = "HYE input checksums changed"
        raise ValueError(msg)
    table = pa.concat_tables([pq.read_table(p) for p in sources])
    if len(table) != 900193 or pc.count_distinct(table["id"]).as_py() != len(table):
        msg = "expected 900,193 distinct precursor IDs"
        raise ValueError(msg)
    indices = np.random.default_rng(SEED).choice(len(table), count, replace=False)
    rows = table.take(indices)
    # Use stable length order for every model and NCE. Set energy explicitly in each arm.
    lengths = pc.utf8_length(pc.replace_substring_regex(rows["peptidoform"], r"\[[^]]+\]", ""))
    rows = rows.take(np.argsort(cast("NDArray[Any]", lengths.to_numpy()), kind="stable")).drop(
        ["nce"]
    )
    pq.write_table(rows, out / "sample.parquet")
    (out / "input.json").write_text(
        json.dumps(
            {
                "shards": hashes,
                "seed": SEED,
                "grid": GRID,
                "held_out": TEST,
                "reference": REFERENCE,
                "count": count,
                "sha256": sha(out / "sample.parquet"),
                "revision": os.environ["REVISION"],
            },
            indent=2,
        )
        + "\n"
    )


def score(
    ids: NDArray[Any], target: NDArray[Any], estimate: NDArray[Any], energy: int, kind: str
) -> list[dict[str, Any]]:
    """Use all eligible ions for spectral angle and base-peak-normalized error."""
    if not (np.isfinite(target).all() and np.isfinite(estimate).all()):
        msg = "non-finite intensity"
        raise ValueError(msg)
    starts = np.r_[0, np.flatnonzero(ids[1:] != ids[:-1]) + 1]
    ends = np.r_[starts[1:], len(ids)]
    rows: list[dict[str, Any]] = []
    for a, b in zip(starts, ends, strict=True):
        x = target[a:b].astype(float)
        y = estimate[a:b].astype(float)
        row: dict[str, Any] = {
            "id": int(ids[a]),
            "nce": energy,
            "kind": kind,
            "fragments": len(x),
            "angle": None,
            "mae": None,
            "overlap": None,
        }
        if x.max() > 0 and y.max() > 0:
            x /= x.max()
            y /= y.max()
            cosine = x @ y / (np.linalg.norm(x) * np.linalg.norm(y))
            # Do not pad short spectra with zero-intensity ions.
            top = min(12, np.count_nonzero(x))
            i = np.argsort(-x, kind="stable")[:top]
            j = np.argsort(-y, kind="stable")[: min(top, np.count_nonzero(y))]
            row.update(
                angle=float(1 - 2 * np.arccos(np.clip(cosine, 0, 1)) / np.pi),
                mae=float(np.mean(np.abs(x - y), dtype=np.float64)),
                overlap=len(set(i) & set(j)) / top,
            )
        rows.append(row)
    return rows


def intact(peaks: pa.Table) -> pa.Table:
    return peaks.filter(pc.match_substring_regex(peaks["annotation"], IONS))


class Record:
    """Retain each original fit-grid spectrum for the fixed control and audit."""

    def __init__(self, model: Any):
        self.model = model
        self.training: dict[float, pa.Table] = {}

    def predict(
        self,
        infer: Any,
        peptides: list[core.Peptide],
        rows: list[dict[str, Any]],
        ids: pa.ChunkedArray[Any],
    ) -> pa.Table:
        energy = rows[0]["nce"]
        if energy in TEST or energy in self.training:
            msg = "leaked or repeated fitting energy"
            raise ValueError(msg)
        result = intact(self.model.predict(infer, peptides, rows, ids))
        self.training[energy] = result
        return result


def _align_native(peaks: pa.Table, native: pa.Table) -> pa.Table:
    native = align(peaks, native)
    peaks = peaks.append_column("native_coefficients", native["coefficients"])
    if not native["knots"].equals(peaks["knots"]):
        msg = "Altimeter and fitted knots differ"
        raise ValueError(msg)
    return native


def compare(
    adapter: Any,
    infer: Any,
    peptides: list[core.Peptide],
    rows: list[dict[str, Any]],
    ids: pa.ChunkedArray[Any],
) -> tuple[pa.Table, list[dict[str, Any]]]:
    obs = Record(adapter)
    native = None
    if isinstance(adapter, Altimeter):
        native = intact(adapter.predict(infer, peptides, rows, ids))
        adapter.retain_splines = False
    fit = Fitted(GRID).predict(obs, infer, peptides, rows, ids)
    if tuple(obs.training) != GRID:
        msg = "training grid changed"
        raise ValueError(msg)
    peaks = fit.select(["id", "annotation", "mz", "coefficients", "knots"])
    info = {"kind": "fitted", "grid": GRID}
    peaks = peaks.replace_schema_metadata({"collision_energy": json.dumps(info)})
    keys = cast("NDArray[Any]", peaks["id"].to_numpy())
    if not np.array_equal(np.unique(keys), np.unique(cast("NDArray[Any]", ids.to_numpy()))):
        msg = "missing precursor after b/y selection"
        raise ValueError(msg)
    result: list[dict[str, Any]] = []
    for e, t in obs.training.items():
        peaks = peaks.append_column(f"train_{int(e)}", align(peaks, t)["intensity"])
    baseline = cast("NDArray[Any]", peaks[f"train_{REFERENCE}"].to_numpy())
    if native is not None:
        native = _align_native(peaks, native)
    for e in TEST:
        actual = intact(adapter.predict(infer, peptides, [dict(r, nce=e) for r in rows], ids))
        direct = align(peaks, actual)["intensity"]
        peaks = peaks.append_column(f"held_out_{e}", direct)
        preds = {"fitted": evaluate_intensity(peaks, e), "fixed": baseline}
        if native is not None:
            preds["native"] = evaluate_intensity(native, e)
        for kind, v in preds.items():
            result.extend(score(keys, cast("NDArray[Any]", direct.to_numpy()), v, e, kind))
    if native is not None:
        adapter.retain_splines = True
    return peaks, result


def worker(out: Path, name: str, index: int, parts: int) -> None:
    start = perf_counter()
    target = out / name
    tmp = target / f"part-{index:03d}"
    tmp.mkdir(parents=True)
    adapter = _adapter("ms2", name)
    if isinstance(adapter, UniSpec):
        adapter.intact_by = True
    configured = EnergyPredictor(adapter, CollisionEnergy(mode="spline", grid=list(GRID)))
    source = pq.read_table(out / "sample.parquet")
    offsets = np.linspace(0, len(source), parts + 1, dtype=int)
    source = source.slice(int(offsets[index]), int(offsets[index + 1] - offsets[index]))
    source = source.append_column("nce", pa.repeat(float(REFERENCE), len(source)))
    rows, peptides = core.validate(source, configured, 128)
    path, weights = verify(name)
    tables: list[pa.Table] = []
    scores: list[dict[str, Any]] = []
    fixed = configured.info["kind"] == "fixed"
    with configured.open(path) as infer:
        for i in range(0, len(rows), 128):
            batch = slice(i, i + 128)
            ids = source["id"].slice(i, 128)
            if fixed:
                peaks = configured.predict(infer, peptides[batch], rows[batch], ids)
                if "coefficients" in peaks.column_names or any(
                    not np.array_equal(
                        evaluate_intensity(peaks, e),
                        cast("NDArray[Any]", peaks["intensity"].to_numpy()),
                    )
                    for e in TEST
                ):
                    msg = "constant intensity changed"
                    raise ValueError(msg)
            else:
                peaks, metrics = compare(adapter, infer, peptides[batch], rows[batch], ids)
                scores.extend(metrics)
            tables.append(peaks)
    if not fixed:
        pq.write_table(
            pa.Table.from_pylist(scores).append_column("model", pa.repeat(name, len(scores))),
            tmp / "metrics.parquet",
            compression="zstd",
        )
    merged = pa.concat_tables(tables)
    pq.write_table(merged, tmp / "predictions.parquet", compression="zstd")
    if pc.count_distinct(merged["id"]).as_py() != len(rows):
        msg = "precursor count mismatch"
        raise ValueError(msg)
    record: dict[str, Any] = {
        "model": name,
        "kind": configured.info["kind"],
        "version": MODELS[name]["version"],
        "weights": weights,
        "precursors": len(rows),
        "fragments": len(merged),
        "elapsed": perf_counter() - start,
    }
    (tmp / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(name, index, len(rows), round(record["elapsed"], 1), flush=True)


def summarize(out: Path) -> None:
    import polars as pl

    info = json.loads((out / "input.json").read_text())
    total = info["count"]
    metrics = pl.read_parquet(str(out / "*/part-*/metrics.parquet"))
    records: list[dict[str, Any]] = []
    for name in MODELS_MS2:
        files = list((out / name).glob("part-*/manifest.json"))
        manifests = [json.loads(f.read_text()) for f in files]
        assert sum(m["precursors"] for m in manifests) == total, name
        records.append(
            {
                "model": name,
                "worker_seconds": sum(m["elapsed"] for m in manifests),
                "fragments": sum(m["fragments"] for m in manifests),
                "workers": len(files),
            }
        )
    pl.DataFrame(records).write_csv(out / "timings.csv")

    def stats(groups: list[str]):
        return (
            metrics.group_by(groups)
            .agg(
                pl.len().alias("pairs"),
                pl.col("id").n_unique().alias("precursors"),
                pl.col("angle").null_count().alias("empty"),
                pl.col("angle").median().alias("median_angle"),
                pl.col("angle").quantile(0.05, interpolation="linear").alias("p05_angle"),
                pl.col("angle").mean().alias("mean_angle"),
                pl.col("mae").mean().alias("mean_mae"),
                pl.col("overlap").mean().alias("top12"),
            )
            .sort(groups)
        )

    by_energy = stats(["model", "kind", "nce"])
    assert by_energy["precursors"].min() == total
    assert by_energy["pairs"].max() == total
    assert by_energy.height == (2 * (len(MODELS_MS2) - 1) + 1) * len(TEST)
    by_energy.write_csv(out / "by-energy.csv")
    summary = stats(["model", "kind"])
    summary.write_csv(out / "summary.csv")
    print(summary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("/input"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--jobs", type=int, default=24)
    p.add_argument("--worker", nargs=3)
    args = p.parse_args()
    out: Path = args.out
    if args.worker:
        model, index, parts = args.worker
        worker(out, model, int(index), int(parts))
        return
    if set(GRID) & set(TEST) or REFERENCE not in GRID:
        msg = "invalid benchmark split"
        raise ValueError(msg)
    start = perf_counter()
    out.mkdir()
    sample(args.input, out, args.count)

    def run(task: tuple[str, int, int]) -> None:
        name, index, n = task
        subprocess.run(
            [sys.executable, __file__, "--out", str(out), "--worker", name, str(index), str(n)],
            check=True,
        )

    tasks: list[tuple[str, int, int]] = []
    for name in MODELS_MS2:
        n = min((args.count + 127) // 128, {"altimeter": 8, "unispec": 5}.get(name, 1))
        tasks.extend((name, j, n) for j in range(n))
    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(run, tasks))
    summarize(out)
    (out / "elapsed.txt").write_text(f"{perf_counter() - start:.3f}\n")


if __name__ == "__main__":
    main()
