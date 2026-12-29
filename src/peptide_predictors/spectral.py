"""A common Polars representation for streamed and persisted spectral libraries."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from . import compact
from .energy import NATIVE_KNOTS
from .torch_models import cubic_basis

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator
    from pathlib import Path

    from numpy.typing import NDArray

    from .config import Fragments

VERSION = 2
ORIGINS = ("origins.parquet", "occurrences.parquet", "proteins.parquet")
FILES = (*ORIGINS, "ions.parquet", "fragments.parquet")
LABEL = r"^([by])([1-9][0-9]*)(?:[-](H2O|NH3))?(?:[+^]([1-9][0-9]*))?$"


def checksum(path: Path) -> str:
    """Hash the file contents for the reusable library manifest."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def publish(stage: Path, dest: Path) -> None:
    """Publish on the same volume, refusing collisions and linking the manifest last."""
    if stage.is_file():
        os.link(stage, dest)
        return
    dest.mkdir()
    linked: list[Path] = []
    try:
        for item in sorted(stage.iterdir(), key=lambda p: p.name == "manifest.json"):
            os.link(item, dest / item.name)
            linked.append(dest / item.name)
    except OSError:
        for path in linked:
            path.unlink()
        dest.rmdir()
        raise


def candidates(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the union of writer-supported b/y annotations, including zero intensities."""
    label = pl.col("annotation")
    signal = "coefficients" if "coefficients" in frame else "intensity"
    return (
        frame.select(
            pl.col("id").cast(pl.Int64).alias("spectrum_id"),
            "annotation",
            pl.col("mz").cast(pl.Float64),
            label.str.extract(LABEL, 1).alias("series"),
            label.str.extract(LABEL, 2).cast(pl.Int32).alias("ordinal"),
            label.str.extract(LABEL, 3).fill_null("noloss").alias("loss"),
            label.str.extract(LABEL, 4).fill_null("1").cast(pl.Int32).alias("fragment_charge"),
            pl.col(signal).cast(
                pl.Array(pl.Float32, 4) if signal == "coefficients" else pl.Float32
            ),
        )
        .drop_nulls("series")
        .with_columns(
            (pl.col("spectrum_id").cum_count().over("spectrum_id") - 1).alias("source_order")
        )
    )


def _dot(weights: NDArray[Any]) -> pl.Expr:
    return (
        pl.sum_horizontal(
            [
                pl.col("coefficients").arr.get(i).cast(pl.Float64) * float(w)
                for i, w in enumerate(weights)
            ]
        )
        .clip(lower_bound=0)
        .cast(pl.Float32)
    )


class Scalar:
    """Keep the original intensity for an energy-independent or fixed spectrum."""

    def __init__(self, energy: dict[str, Any], nce: float, area: bool) -> None:  # noqa: ARG002 - shared adapter signature
        """Check whether the requested NCE matches the fixed spectrum."""
        if energy["nce"] is not None and energy["nce"] != nce:
            msg = f"fixed spectrum is valid only at NCE {energy['nce']}"
            raise ValueError(msg)

    def evaluate(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Attach reference intensities and the scores used for fragment ranking."""
        return frame.with_columns(pl.col("intensity").alias("score"))


class Curve:
    """Evaluate cubic fragment curves and derive ranking scores."""

    def __init__(self, energy: dict[str, Any], nce: float, area: bool) -> None:
        """Check the spline domain and precompute evaluation and ranking weights."""
        knots = np.asarray(energy["knots"], dtype=np.float32)
        if not np.array_equal(knots, NATIVE_KNOTS.astype(np.float32)):
            msg = "unexpected library knots"
            raise ValueError(msg)
        if not knots[0] < nce < knots[-1]:
            msg = "NCE outside spline domain"
            raise ValueError(msg)
        grid = np.asarray(energy["grid"], dtype=float)
        if energy["kind"] == "fitted" and not grid[0] <= nce <= grid[-1]:
            msg = "NCE outside fitted range"
            raise ValueError(msg)
        basis = cubic_basis(np.broadcast_to(knots, (len(grid) + 1, 8)), np.r_[nce, grid])
        self.value = _dot(basis[0])
        self.score = self.value
        if area:
            weights = np.diff(grid) / (grid[-1] - grid[0])
            self.score = _dot(weights @ ((basis[1:-1] + basis[2:]) / 2))

    def evaluate(self, frame: pl.DataFrame) -> pl.DataFrame:
        """Attach reference intensities and the scores used for fragment ranking."""
        return frame.with_columns(self.value.alias("intensity"), self.score.alias("score"))


def ion_mask(f: Fragments) -> pl.Expr:
    """Apply ion type, loss and charge limits once per distinct annotation."""
    keep = pl.lit(True)
    if f.charges:
        keep &= pl.col("fragment_charge").is_in(f.charges)
    if f.ion_types:
        keep &= pl.col("series").is_in(f.ion_types)
    if f.neutral_losses is not None:
        keep &= pl.col("loss").is_in(["noloss", *f.neutral_losses])
    return keep


def select(frame: pl.DataFrame, f: Fragments) -> pl.DataFrame:
    """Rank within complete precursors, preserving source order on ties."""
    return rank(frame.filter(ion_mask(f)), f).rename(
        {
            "series": "Fragment.Type",
            "ordinal": "Fragment.Series.Number",
            "loss": "Fragment.Loss.Type",
            "fragment_charge": "Fragment.Charge",
        }
    )


def rank(frame: pl.DataFrame, f: Fragments) -> pl.DataFrame:
    """Apply mass, score, count and normalization rules to eligible ions."""
    keep = pl.col("mz").is_between(f.min_mz or 0, f.max_mz or float("inf"))
    ranked = (
        frame.filter(keep, pl.col("score") > 0)
        .filter(
            pl.col("score") >= (f.min_relative_intensity or 0) * pl.col("score").max().over("id")
        )
        .with_columns(pl.col("id").rle_id().alias("_order"))
        .sort("_order", "score", "source_order", descending=[False, True, False])
        .drop("_order")
    )
    if f.top_n:
        ranked = ranked.filter(pl.col("id").cum_count().over("id") <= f.top_n)
    ranked = ranked.filter(pl.len().over("id") >= (f.min_fragments or 1))
    scale = pl.col("intensity").max().over("id")
    return ranked.with_columns(
        pl.when(scale > 0)
        .then(pl.col("intensity") / scale)
        .otherwise(0.0)
        .cast(pl.Float32)
        .alias("Relative.Intensity")
    ).rename({"mz": "Product.Mz"})


def _scan(path: Path, *, packing: bool = False) -> Iterator[pl.DataFrame]:
    """Coalesce a group split at a scan boundary before filtering and ranking."""
    tail = None
    scan = pl.scan_parquet(path, glob=False)
    if packing:
        scan = scan.select(
            "spectrum_id",
            "source_order",
            "mz",
            "annotation",
            pl.selectors.by_name("coefficients", "intensity", require_all=False),
        )
    for chunk in scan.collect_batches(chunk_size=524288 if packing else 131072):
        batch = chunk
        if tail is not None:
            batch = pl.concat([tail, batch])
        last = batch["spectrum_id"][-1]
        rest = batch.filter(pl.col("spectrum_id") != last)
        tail = batch.slice(len(rest))
        if len(rest):
            yield rest
    if tail is not None:
        yield tail


def _files(meta: dict[str, Any]) -> tuple[str, ...]:
    if meta["library_version"] == 1:
        return FILES
    mobility = ("im.parquet",) if meta["settings"]["predictors"].get("im") else ()
    return (*ORIGINS, "precursors.parquet", "rt.parquet", *mobility, *compact.files(meta))


def _ions(root: Path, meta: dict[str, Any]) -> pl.DataFrame:
    from . import properties

    old = meta["library_version"] == 1
    ions = pl.read_parquet(root / ("ions.parquet" if old else "precursors.parquet"), glob=False)
    if not old:
        for task in properties.COLUMNS:
            if f"{task}.parquet" in meta["files"]:
                ions = properties.join(ions, root / f"{task}.parquet", task, meta["targets"])
    return ions


@dataclass
class Spectra:
    """Pair precursor metadata with a stream of complete fragment groups."""

    dataset: Path
    ions: pl.DataFrame
    batches: Iterable[pl.DataFrame]
    meta: dict[str, Any]

    def checked(self) -> Iterator[pl.DataFrame]:
        """Validate identities, numeric ranges and complete, disjoint batches."""
        seen: set[int] = set()
        for frame in self.batches:
            if not len(frame):
                continue
            ids = frame["spectrum_id"].unique().to_list()
            if seen.intersection(ids):
                msg = "spectrum repeated across fragment batches"
                raise ValueError(msg)
            seen.update(ids)
            if self.meta["collision_energy"]["kind"] == "fixed":
                signal = pl.col("intensity")
            else:
                signal = pl.col("coefficients").arr.explode(empty_as_null=False)
            if any(frame.null_count().row(0)) or frame.select(
                (signal.is_not_null() & signal.is_finite() & (signal >= 0)).all(),
                (pl.col("mz").is_finite() & (pl.col("mz") > 0)).all(),
            ).row(0) != (True, True):
                msg = "invalid fragment in library"
                raise ValueError(msg)
            yield frame
        if seen != set(self.ions["spectrum_id"].to_list()):
            msg = "fragment IDs do not match precursor coverage"
            raise ValueError(msg)

    def write_fragments(self, path: Path) -> int:
        """Validate and stream spectra independently of RT and mobility."""
        count = 0
        with ExitStack() as stack:
            writer = None
            for batch in self.checked():
                table = batch.to_arrow()
                if writer is None:
                    writer = stack.enter_context(
                        pq.ParquetWriter(path, table.schema, compression="zstd")
                    )
                writer.write_table(table)
                count += len(batch)
        if not count:
            msg = "no candidate fragments"
            raise ValueError(msg)
        return count

    def save(self, root: Path, fragments: Path | None = None) -> None:
        """Publish portable immutable MS2 files and one property row per target."""
        from . import artifacts, properties

        root.mkdir()
        if fragments is None:
            count = compact.pack(root, self.ions, self.checked(), self.meta)
        else:
            self.meta["ms2_storage"] = {
                name: artifacts.link(fragments / name, root / name)
                for name in compact.files(self.meta)
            }
            count = pq.ParquetFile(root / "fragments.parquet").metadata.num_rows
        for name in ORIGINS:
            artifacts.link(self.dataset / name, root / name)
        targets = self.ions.filter(pl.col("role") == "target")
        columns: list[str] = []
        for task, fields in properties.COLUMNS.items():
            if fields[0] in self.ions:
                targets.select(pl.col("pair").alias("id"), *fields).write_parquet(
                    root / f"{task}.parquet"
                )
                columns.extend(fields)
        self.ions.drop(columns).write_parquet(root / "precursors.parquet")
        self.meta["library_version"] = VERSION
        self.meta.update(
            format="parquet",
            precursors=len(self.ions),
            fragments=count,
            files={key: checksum(root / key) for key in _files(self.meta)},
        )
        (root / "manifest.json").write_text(json.dumps(self.meta, indent=2, allow_nan=False) + "\n")

    @classmethod
    def read(cls, root: Path) -> Spectra:
        """Verify a saved library before exposing its lazy fragment stream."""
        meta: dict[str, Any] | None = json.loads((root / "manifest.json").read_text())
        if (
            not isinstance(meta, dict)
            or meta.get("library_version") not in (1, VERSION)
            or meta.get("format") != "parquet"
            or not isinstance(meta.get("files"), dict)
            or set(meta["files"]) != set(_files(meta))
        ):
            msg = "unsupported or incomplete spectral library manifest"
            raise ValueError(msg)
        for key in _files(meta):
            if checksum(root / key) != meta["files"][key]:
                msg = f"library checksum mismatch: {key}"
                raise ValueError(msg)
        cfg = meta["settings"]
        energy = meta["collision_energy"]
        model = meta["models"]["ms2"]
        settings = cfg["collision_energy"]
        kind = (
            "fixed"
            if settings["mode"] == "fixed"
            else "native"
            if model == "altimeter"
            else "fitted"
        )
        if model != cfg["predictors"]["ms2"]["model"] or energy["kind"] != kind:
            msg = "inconsistent library model or energy representation"
            raise ValueError(msg)
        if kind == "fixed":
            expected = None if model == "ms2pip-hcd2021" else cfg["instrument"]["nce"]
            if energy["nce"] != expected:
                msg = "inconsistent fixed spectrum energy"
                raise ValueError(msg)
        elif energy["grid"] != settings["grid"]:
            msg = "inconsistent collision energy grid"
            raise ValueError(msg)
        old = meta["library_version"] == 1
        ions = _ions(root, meta)
        path = root / "fragments.parquet"
        if (
            len(ions) != meta["precursors"]
            or ions["id"].n_unique() != len(ions)
            or pq.ParquetFile(path).metadata.num_rows != meta["fragments"]
        ):
            msg = "invalid library row counts or precursor IDs"
            raise ValueError(msg)
        return cls(root, ions, _scan(path) if old else compact.scan(root, meta), meta)

    def selected(
        self, ions: pl.DataFrame, f: Fragments, nce: float, *, area: bool = False
    ) -> Iterator[pl.DataFrame]:
        """Map spectra to engine IDs, evaluate intensities and filter peaks."""
        energy = self.meta["collision_energy"]
        evaluator = {"fixed": Scalar, "fitted": Curve, "native": Curve}[energy["kind"]](
            energy, nce, area
        )
        mapping = ions.select("spectrum_id", "id").sort("spectrum_id")
        if mapping["spectrum_id"].n_unique() != len(mapping):
            msg = "ambiguous spectrum identity within one engine"
            raise ValueError(msg)
        for frame in self.checked():
            # Search only the current batch. Hashing the entire precursor table per batch
            # makes streaming quadratic on a full proteome.
            ids = frame["spectrum_id"].unique()
            at = mapping["spectrum_id"].search_sorted(ids)
            valid = at < len(mapping)
            at = at.filter(valid)
            # search_sorted can point to the next greater ID in gaps between roles.
            # Skip disjoint batches before joining multi-chunk fixed-size arrays.
            matches = at.filter(mapping["spectrum_id"].gather(at) == ids.filter(valid))
            if matches.is_empty():
                continue
            subset = mapping[matches]
            peaks = frame.join(subset, on="spectrum_id", how="inner", maintain_order="left")
            retained = select(evaluator.evaluate(peaks), f)
            if len(retained):
                yield retained
