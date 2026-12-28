"""Constant and cubic fragment intensities shared by all MS2 adapters."""

# Arrow and NumPy stubs expose partially typed member signatures.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import json
from functools import lru_cache
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from .core import Peptide, check_nce
from .torch_models import Altimeter, UniSpec, cubic_basis

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import ArrayLike, NDArray

    from .config import CollisionEnergy


_MAX_CONDITION = 1e6
_MATRIX_DIMENSIONS = 2


def _basis(knots: NDArray[Any], energies: ArrayLike) -> NDArray[np.float64]:
    return cubic_basis(np.broadcast_to(knots, (np.size(energies), 8)), np.asarray(energies, float))


NATIVE_KNOTS = np.array([6, 13, 21.974304, 25.269434, 33.012802, 39.290993, 48, 55])


class SplineFit:
    """Precompute the least-squares projections for a shared cubic basis."""

    def __init__(self, grid: tuple[float, ...]) -> None:
        """Precompute the cubic design and its nonnegative fit projections."""
        self.grid = tuple(grid)
        # Use the pinned Altimeter knot spacing, affinely scaled for other grids.
        native = NATIVE_KNOTS
        self.knots = (grid[0] + (native - 20) * (grid[-1] - grid[0]) / 21).astype(np.float32)
        self.design = _basis(self.knots, grid)
        if not np.isfinite(self.design).all() or np.linalg.cond(self.design) > _MAX_CONDITION:
            msg = "energy grid cannot resolve four independent spline coefficients"
            raise ValueError(msg)
        # A nonnegative least-squares optimum is the unrestricted projection
        # or lies on a face of the positive orthant. Only four coefficients.
        self.projections: list[tuple[NDArray[np.intp], NDArray[np.float64]]] = []
        for mask in range(15, 0, -1):
            cols = np.flatnonzero(mask & (1 << np.arange(4)))
            self.projections.append((cols, np.linalg.pinv(self.design[:, cols])))

    def fit(self, observations: ArrayLike) -> NDArray[np.float32]:
        """Return one set of nonnegative coefficients per fragment (rows by NCE)."""
        y = np.asarray(observations, dtype=np.float64)
        if (
            y.ndim != _MATRIX_DIMENSIONS
            or y.shape[1] != len(self.grid)
            or not np.isfinite(y).all()
            or (y < 0).any()
        ):
            msg = "expected finite nonnegative intensities for the entire energy grid"
            raise ValueError(msg)
        result = y @ self.projections[0][1].T
        bad = np.flatnonzero((result < 0).any(axis=1))
        if len(bad):
            subset = y[bad]
            result[bad] = 0
            best = np.sum(subset**2, axis=1)
            for cols, projection in self.projections[1:]:
                trial = subset @ projection.T
                valid = (trial >= 0).all(axis=1)
                residual = trial @ self.design[:, cols].T - subset
                error = np.sum(residual**2, axis=1)
                update = valid & (error < best)
                rows = bad[update]
                result[rows] = 0
                result[np.ix_(rows, cols)] = trial[update]
                best[update] = error[update]
        return result.astype(np.float32)


@lru_cache(maxsize=16)
def fitter(grid: tuple[float, ...]) -> SplineFit:
    """Reuse the design matrix for repeated fits on the same energy grid."""
    return SplineFit(grid)


def _matrix(table: pa.Table, column: str, size: int) -> NDArray[np.float32]:
    return np.asarray(pc.list_flatten(table[column]).to_numpy(), dtype=np.float32).reshape(-1, size)


def evaluate_intensity(peaks: pa.Table, nce: float) -> NDArray[Any]:
    """Evaluate saved peaks in native units. A fixed library returns its one intensity."""
    check_nce(nce)
    if "coefficients" not in peaks.column_names:
        return cast("NDArray[Any]", peaks["intensity"].to_numpy())
    info = json.loads((peaks.schema.metadata or {}).get(b"collision_energy", b"{}"))
    if info.get("kind") == "fitted" and not info["grid"][0] <= nce <= info["grid"][-1]:
        msg = "NCE outside fitted range"
        raise ValueError(msg)
    if not len(peaks):
        return np.empty(0, dtype=np.float32)
    knots = _matrix(peaks, "knots", 8)
    if not (knots == knots[0]).all() or not knots[0, 0] < nce < knots[0, -1]:
        msg = "expected shared knots covering requested NCE"
        raise ValueError(msg)
    return np.maximum(_matrix(peaks, "coefficients", 4) @ _basis(knots[0], [nce])[0], 0)


def _attach(
    peaks: pa.Table, coefficients: NDArray[np.float32], knots: NDArray[np.float32]
) -> pa.Table:
    for name, values, size in (
        ("coefficients", coefficients, 4),
        ("knots", np.broadcast_to(knots, (len(peaks), 8)), 8),
    ):
        peaks = peaks.append_column(
            name,
            cast(
                "pa.Array[Any]", pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), size)
            ),
        )
    return peaks


def align(reference: pa.Table, other: pa.Table) -> pa.Table:
    """Align by precursor and full ion annotation. Never equate missing peaks with zero."""
    fields = ["id", "annotation", "mz"]
    if reference.select(fields).equals(other.select(fields)):
        return other
    index = {
        (key, label): i
        for i, (key, label) in enumerate(
            zip(other["id"].to_pylist(), other["annotation"].to_pylist(), strict=True)
        )
    }
    order = [
        index.get(k, -1)
        for k in zip(reference["id"].to_pylist(), reference["annotation"].to_pylist(), strict=True)
    ]
    if (
        len(reference) != len(other)
        or len(index) != len(other)
        or len(set(order)) != len(other)
        or -1 in order
    ):
        msg = "fragment identities changed across energies"
        raise ValueError(msg)
    aligned = other.take(order)
    if not aligned.select(fields).equals(reference.select(fields)):
        msg = "fragment masses changed across energies"
        raise ValueError(msg)
    return aligned


def _replace(table: pa.Table, name: str, array: pa.Array[Any]) -> pa.Table:
    return table.set_column(table.column_names.index(name), name, array)


class Fixed:
    """Evaluate a spectrum once at the requested energy."""

    kind = "fixed"

    def predict(
        self,
        adapter: Any,
        infer: Any,
        peptides: Sequence[Peptide],
        rows: Sequence[dict[str, Any]],
        ids: pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Pass the requested energy directly to the adapter."""
        return adapter.predict(infer, peptides, rows, ids)


class Native(Fixed):
    """Retain coefficients predicted by the native model."""

    kind = "native"


class Fitted:
    """Fit fragment curves to spectra sampled on an energy grid."""

    kind = "fitted"

    def __init__(self, grid: tuple[float, ...]) -> None:
        """Select a reusable fitter for the requested energy grid."""
        self.fit = fitter(grid)

    def _sample(
        self,
        adapter: Any,
        infer: Any,
        peptides: Sequence[Peptide],
        rows: Sequence[dict[str, Any]],
        ids: pa.ChunkedArray[Any],
    ) -> tuple[pa.Table, NDArray[np.float32]]:
        """Align peaks by identity or reuse a fixed UniSpec dictionary."""
        if isinstance(adapter, UniSpec):
            return adapter.sample_grid(infer, peptides, rows, ids, self.fit.grid)
        first: pa.Table | None = None
        values: list[NDArray[Any]] = []
        for nce in self.fit.grid:
            peaks: pa.Table = adapter.predict(
                infer, peptides, [dict(row, nce=nce) for row in rows], ids
            )
            if first is None:
                first = peaks
            values.append(np.asarray(align(first, peaks)["intensity"].to_numpy(), dtype=np.float32))
        # SplineFit requires at least four independent observations.
        return cast("pa.Table", first), np.column_stack(values)

    def predict(
        self,
        adapter: Any,
        infer: Any,
        peptides: Sequence[Peptide],
        rows: Sequence[dict[str, Any]],
        ids: pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Align peaks across energies and fit nonnegative coefficients per fragment."""
        first, samples = self._sample(adapter, infer, peptides, rows, ids)
        coef = self.fit.fit(samples)
        ref = np.asarray([r["nce"] for r in rows])
        positions = np.asarray(pc.index_in(first["id"], value_set=ids).to_numpy(), dtype=np.intp)
        basis = _basis(self.fit.knots, ref)
        intensity = np.einsum("ij,ij->i", coef, basis[positions])
        first = _replace(first, "nce", pa.array(ref[positions], type=pa.float64()))
        first = _replace(first, "intensity", pa.array(intensity, type=pa.float32()))
        return _attach(first, coef, self.fit.knots)


class EnergyPredictor:
    """One weight load and one length ordering for all energies of a batch."""

    def __init__(
        self, adapter: Any, settings: CollisionEnergy, *, pioneer: bool = False, raw: bool = False
    ) -> None:
        """Select fixed, native or fitted intensities for the MS2 adapter."""
        self.adapter = adapter
        self.name = adapter.name
        self.open = adapter.open
        self.sort_by_length_above = getattr(adapter, "sort_by_length_above", None)
        self.fields = tuple(k for k in adapter.fields if not (raw and k == "nce"))
        self.raw = raw
        self.strategy = Fixed()
        self.ranking = "reference"
        if settings.mode == "spline" and "nce" in adapter.fields:
            if isinstance(adapter, Altimeter):
                self.strategy = Native()
            else:
                settings = settings.model_copy(update={"grid": settings.fit_grid(self.name)})
                self.strategy = Fitted(settings.energies)
            self.ranking = settings.ranking
        elif pioneer and settings.mode == "auto" and isinstance(adapter, Altimeter):
            self.strategy = Native()
        if isinstance(adapter, Altimeter):
            adapter.retain_splines = self.strategy.kind == "native"
        if self.strategy.kind != "fixed" and isinstance(adapter, (Altimeter, UniSpec)):
            adapter.peak_limit = None
        self.settings = settings
        self.info: dict[str, Any] = {"kind": self.strategy.kind, "ranking": self.ranking}
        if self.strategy.kind == "fitted" or self.ranking == "area":
            self.info["grid"] = list(settings.energies)
        self.metadata = {**adapter.metadata, "collision_energy": json.dumps(self.info)}

    def validate(self, peptide: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        if self.raw and "nce" in self.adapter.fields:
            row["nce"] = self.settings.reference_nce or 30.0
        self.adapter.validate(peptide, row)
        grid = self.settings.energies
        if self.strategy.kind == "fitted" and not grid[0] <= row["nce"] <= grid[-1]:
            msg = "reference NCE outside fitted range"
            raise ValueError(msg)

    def predict(
        self,
        infer: Any,
        peptides: Sequence[Peptide],
        rows: Sequence[dict[str, Any]],
        ids: pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        peaks = self.strategy.predict(self.adapter, infer, peptides, rows, ids)
        if self.ranking == "area":
            grid = self.settings.energies
            knots = np.asarray(peaks["knots"][0].as_py())
            # Trapezoidal mean over the grid. Preserve the reference intensity separately.
            basis = _basis(knots, grid)
            weights = np.diff(grid) / (grid[-1] - grid[0])
            mean = weights @ ((basis[1:] + basis[:-1]) / 2)
            scores = _matrix(peaks, "coefficients", 4) @ mean
            peaks = peaks.append_column("energy_score", pa.array(scores, type=pa.float32()))
        return peaks
