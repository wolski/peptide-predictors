# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""CPU adapters for Chronologer, UniSpec and Altimeter."""

from __future__ import annotations

import platform
import re
import sys
from collections import defaultdict
from contextlib import contextmanager
from threading import Lock
from typing import TYPE_CHECKING, Any, ClassVar, cast

import numpy as np
import pyarrow as pa

from ._koina import rt
from ._koina.altimeter import FragmentFilter
from ._koina.unispec import NCE2eV, UniSpecMath
from .core import OXIDATION, IonLayout, check_charge, check_nce, spectrum

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from pathlib import Path

    from numpy.typing import NDArray

    from peptide_predictors.core import Peptide


def _fixed_list(values: NDArray[Any], size: int) -> pa.Array[Any]:
    return cast("pa.Array[Any]", pa.FixedSizeListArray.from_arrays(pa.array(values.ravel()), size))


class TorchCPU:
    """Load a local TorchScript checkpoint in CPU inference mode."""

    @staticmethod
    @contextmanager
    def open(path: Path) -> Generator[Callable[..., Any]]:
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        import torch

        model = torch.jit.load(str(path), map_location="cpu").eval()

        def predict(*args: NDArray[Any]) -> Any:
            with torch.inference_mode():
                return model(*(torch.from_numpy(x) for x in args))

        yield predict


class Chronologer(TorchCPU):
    """Estimate retention as a percentage of acetonitrile."""

    name = "chronologer"
    fields = ()
    metadata: ClassVar[dict[str, str]] = {"scale": "%ACN"}
    mods: ClassVar[set[tuple[str, int]]] = {
        (key[0], int(key[2:])) for key in rt.amino_acid_unimod_map
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:  # noqa: ARG002 - shared adapter signature
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(max_length=50, mods=self.mods, nterm={1, 737, 739}, require_cam=False)
        for i, mod in p.mods.items():
            if mod in {27, 28, 385} and (i or p.nterm):
                msg = "cyclization requires a free N-terminal residue"
                raise ValueError(msg)

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        x = np.zeros((len(rows), 52), dtype=np.int64)
        for j, p in enumerate(peptides):
            x[j, 0] = rt.n_terminal_mod_map[str(p.nterm or "")]
            for i, aa in enumerate(p.sequence):
                x[j, i + 1] = (
                    rt.amino_acid_unimod_map[f"{aa}-{p.mods[i]}"]
                    if i in p.mods
                    else rt.amino_acids[aa]
                )
            x[j, 0] = {23: 41, 24: 40}.get(x[j, 1], x[j, 0])
            x[j, len(p.sequence) + 1] = 44
        values = infer(x).numpy().reshape(-1)
        if not np.isfinite(values).all():
            msg = "non-finite retention prediction"
            raise ValueError(msg)
        return pa.Table.from_pydict({"id": ids, "rt": values})


_UNISPEC_BACKEND_LOCK = Lock()


class UniSpec(TorchCPU):
    """Compute instrument-specific fragment spectra with UniSpec."""

    peak_limit: int | None = 200
    intact_by = False
    name = "unispec"
    fields = ("charge", "nce", "instrument")
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "base peak before top-200 selection and invalid-ion filtering"
    }
    allowed: ClassVar[dict[str, range]] = {
        "LUMOS": range(1, 9),
        "QE": range(2, 6),
        "QEHFX": range(2, 6),
        "ELITE": range(2, 6),
        "VELOS": range(2, 5),
    }

    def __init__(self) -> None:
        """Load the local ion dictionary and mass tables."""
        self.math = UniSpecMath()

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(max_length=40)
        check_nce(row["nce"])
        check_charge(row["charge"], 8)
        instrument = row["instrument"]
        if not isinstance(instrument, str) or row["charge"] not in self.allowed.get(
            instrument.upper(), ()
        ):
            msg = "unsupported instrument/charge for UniSpec"
            raise ValueError(msg)

    def _features(
        self, peptides: Sequence[Peptide], rows: Sequence[dict[str, Any]]
    ) -> tuple[
        list[tuple[str, list[tuple[int, int]], int, float, float]], list[float], NDArray[Any]
    ]:
        info: list[tuple[str, list[tuple[int, int]], int, float, float]] = []
        masses: list[float] = []
        for p, r in zip(peptides, rows, strict=True):
            mods = list(p.mods.items())
            z = r["charge"]
            mz = self.math.calcmass(p.sequence, z, mods, "p")
            masses.append(mz)
            ev = NCE2eV(r["nce"], mz, z, r["instrument"])
            info.append((p.sequence, mods, z, ev, r["nce"]))
        return info, masses, np.stack([self.math.inptsr(item) for item in info])

    @staticmethod
    def _scores(infer: Callable[..., Any], features: NDArray[Any]) -> NDArray[Any]:
        if sys.platform == "linux" and platform.machine() in {"aarch64", "arm64"}:
            import torch

            # On Ampere oneDNN misses the public 1e-6 intensity tolerance. Its
            # flag is process-wide, so concurrent UniSpec calls must not overlap.
            with _UNISPEC_BACKEND_LOCK, torch.backends.mkldnn.flags(enabled=False):
                scores = infer(features)
        else:
            scores = infer(features)
        raw = scores.numpy().copy()
        if not np.isfinite(raw).all() or (raw.max(axis=1) <= 0).any():
            msg = "invalid UniSpec spectrum"
            raise ValueError(msg)
        return raw

    def _indices(self) -> list[int] | None:
        if not self.intact_by or self.peak_limit is not None:
            return None
        return [
            i
            for i, label in enumerate(self.math.dictionary)
            if re.fullmatch(r"[by]\d+(?:\^\d+)?", label)
        ]

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        info, _, features = self._features(peptides, rows)
        raw = self._scores(infer, features)
        mz, y, labels = self.math.ToSpec(
            raw, info, top=self.peak_limit or raw.shape[1], ion_indices=self._indices()
        )
        result = spectrum(ids, rows, labels, mz, y, y != -1)
        indices = np.nonzero(y != -1)[0]
        return result.append_column(
            "instrument", pa.array([r["instrument"] for r in rows]).take(indices)
        )

    def layout(self, peptides: list[Peptide], rows: list[dict[str, Any]]) -> IonLayout:
        """Map the model's output columns to the common library layout."""
        info, _, _ = self._features(peptides, rows)
        mz, labels, columns = self.math.grid_layout(info, None)
        return IonLayout(labels, mz, mz > self.math.minimum_mz, columns)

    def intensities(
        self, infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]]
    ) -> NDArray[Any]:
        """Predict normalized intensities in network column order."""
        _, _, features = self._features(peptides, rows)
        raw = self._scores(infer, features)
        raw /= raw.max(axis=1, keepdims=True)
        return raw

    def sample_grid(
        self,
        infer: Callable[..., Any],
        peptides: Sequence[Peptide],
        rows: Sequence[dict[str, Any]],
        ids: pa.ChunkedArray[Any],
        grid: tuple[float, ...],
    ) -> tuple[pa.Table, NDArray[np.float32]]:
        """Reuse masses, ion eligibility and annotation order across all fitted energies."""
        info, masses, features = self._features(peptides, rows)
        mz, labels, columns = self.math.grid_layout(info, self._indices())
        valid = mz > self.math.minimum_mz
        index = np.nonzero(valid)[0]
        columns = columns[valid]
        values = np.empty((len(index), len(grid)), dtype=np.float32)
        for j, nce in enumerate(grid):
            # The last channel is the only energy-dependent UniSpec feature.
            features[:, -1, :] = np.array(
                [
                    NCE2eV(nce, mz0, r["charge"], r["instrument"]) / 100
                    for mz0, r in zip(masses, rows, strict=True)
                ]
            )[:, None]
            raw = self._scores(infer, features)
            raw /= raw.max(axis=1, keepdims=True)
            values[:, j] = raw[index, columns]
        signal = np.zeros(mz.shape, dtype=np.float32)
        signal[valid] = values[:, 0]
        first = spectrum(ids, list(rows), labels, mz, signal, valid)
        instrument = pa.array([r["instrument"] for r in rows]).take(index)
        return first.append_column("instrument", instrument), values


def cubic_basis(
    knots: NDArray[np.float32] | NDArray[np.float64], x: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Cox-de Boor recurrence for all four cubic basis functions per precursor."""
    x = x[:, None]
    if np.any(np.diff(knots, axis=1) <= 0) or not np.isfinite(knots).all():
        msg = "expected strictly increasing finite Altimeter knots"
        raise ValueError(msg)
    b = ((knots[:, :-1] <= x) & (x < knots[:, 1:])).astype(np.float64)
    for degree in range(1, 4):
        alpha = (x - knots[:, :-degree]) / (knots[:, degree:] - knots[:, :-degree])
        b = alpha[:, :-1] * b[:, :-1] + (1 - alpha[:, 1:]) * b[:, 1:]
    return b


class AltimeterSplines(TorchCPU):
    """Expose Altimeter coefficients and knots for retained fragments."""

    peak_limit: int | None = 200
    name = "altimeter"
    fields = ("charge",)
    metadata: ClassVar[dict[str, str]] = {
        "immonium_mz": "independent composition per annotation",
        "energy_axis": "NCE",
        "basis": "cubic B-spline",
        "normalization": "native",
    }
    alphabet = "ARNDCQEGHILKMFPSTWYVX"

    def __init__(self) -> None:
        """Prepare the fragment dictionary and ion filters."""
        self.ions = FragmentFilter()

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(max_length=40)
        check_charge(row["charge"], 7)

    def _fragments(
        self, infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]]
    ) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
        features = np.zeros((len(rows), 23, 40), dtype=np.float32)
        charge = np.array([[row["charge"]] for row in rows], dtype=np.float32)
        for j, p in enumerate(peptides):
            codes = [self.alphabet.index(a) for a in p.sequence.ljust(40, "X")]
            features[j, codes, np.arange(40)] = 1
            features[j, 21, :] = 1
            for i, mod in p.mods.items():
                features[j, 21, i] = 0
                # Koina clears the unmodified channel for either PTM.
                # Only oxidized M has a separate positive channel.
                features[j, 22, i] = int(mod == OXIDATION)
        coefs, knots, auc = [v.numpy().copy() for v in infer(features, charge)]
        if not all(np.isfinite(v).all() for v in (coefs, knots, auc)):
            msg = "non-finite Altimeter output"
            raise ValueError(msg)
        mz = np.full_like(auc, -1)
        for j, p in enumerate(peptides):
            invalid = self.ions.filter(
                p.sequence,
                defaultdict(int, p.mods),
                rows[j]["charge"],
                mz[j],
                return_b=True,
                return_y=True,
                return_p=True,
                return_imm=True,
                min_length=1,
                by_NLs=["", "H2O", "NH3"],
                min_mz=0,
                max_mz=np.inf,
            )
            auc[j, invalid] = -np.inf
        order = np.argsort(-auc, axis=1)[:, : self.peak_limit]
        index = np.arange(len(rows))[:, None]
        return order, mz[index, order], coefs.transpose(0, 2, 1)[index, order], knots

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        order, mz, coef, knots = self._fragments(infer, peptides, rows)
        valid = mz > 0
        i = np.asarray(np.nonzero(valid)[0], dtype=np.intp)
        return pa.Table.from_pydict(
            {
                "id": ids.take(i),
                "fragment_index": order[valid].astype(np.int32),
                "annotation": self.ions.ion_names[order[valid]],
                "mz": mz[valid].astype(np.float64),
                "coefficients": _fixed_list(coef[valid], 4),
                "knots": _fixed_list(knots[i], 8),
            }
        )


class Altimeter(AltimeterSplines):
    """Evaluate Altimeter fragment curves at a precursor-specific energy."""

    retain_splines = False
    fields = ("charge", "nce")
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "native linear spline intensity",
        "immonium_mz": "independent composition per annotation",
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        super().validate(p, row)
        check_nce(row["nce"], 6, 55)

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        order, mz, coef, knots = self._fragments(infer, peptides, rows)
        basis = cubic_basis(knots, np.array([r["nce"] for r in rows], dtype=np.float64))
        y = np.asarray(np.einsum("ijk,ik->ij", coef, basis), dtype=np.float64)
        valid = mz > 0
        peaks = spectrum(ids, rows, self.ions.ion_names[order], mz, np.maximum(y, 0), valid)
        if self.retain_splines:
            i = np.asarray(np.nonzero(valid)[0], dtype=np.intp)
            peaks = peaks.append_column("coefficients", _fixed_list(coef[valid], 4)).append_column(
                "knots", _fixed_list(knots[i], 8)
            )
        return peaks
