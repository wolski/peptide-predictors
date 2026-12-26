# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""MS²PIP 4.2.0 HCD2021 using verified XGBoost files on disk."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pyarrow as pa

from .core import check_charge
from .model_runtime import isolated
from .ptm import SHIFTS

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from numpy.typing import NDArray

    from peptide_predictors.core import Peptide


_MIN_RESIDUES = 4


class MS2PIP:
    """Generate HCD2021 spectra with local XGBoost weights."""

    name = "ms2pip-hcd2021"
    sort_by_length_above = 0
    fields = ("charge",)
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "linear max(0, 2**log2_intensity - 0.001)",
        "energy": "model default, not NCE-conditioned",
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(max_length=100, require_cam=False)
        if len(p.sequence) < _MIN_RESIDUES:
            msg = "expected at least 4 residues"
            raise ValueError(msg)
        check_charge(row["charge"], 6)

    def open(self, path: Path) -> AbstractContextManager[Callable[..., Any]]:
        # XGBoost and PyTorch can load conflicting OpenMP libraries on macOS.
        # A fresh process also applies the DMatrix thread limit before import.
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        return isolated(self.name, path)

    @staticmethod
    @contextmanager
    def network(path: Path) -> Generator[Callable[..., Any]]:
        """Open the local model and expose its batch inference callable."""
        from ms2pip._utils.xgb_models import load_xgb_models, predict_intensities
        from ms2pip.constants import MODELS
        from ms2pip.core import NUM_FEATURES
        from ms2rescore_rs import ms2pip_compute_features, ms2pip_compute_theoretical_mz

        # The high-level batch API can download files and rechecks nearly 1 GB
        # per batch. The registry already verified these exact files once.
        spec = MODELS["HCD2021"]
        threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
        weights = load_xgb_models(spec, path, threads)

        def infer(sequences: NDArray[Any], counts: NDArray[Any]) -> Any:
            sequence_list: list[str] = sequences.tolist()
            sizes: list[int] = counts.tolist()
            mz = ms2pip_compute_theoretical_mz(
                sequence_list, ["b", "y"], spec["fragmentation"], "monoisotopic"
            )
            blocks = ms2pip_compute_features(sequence_list)
            matrix = np.concatenate([b.reshape(-1, NUM_FEATURES) for b in blocks])
            intensity = predict_intensities(
                matrix, sizes, spec, path, processes=threads, xgb_models=weights
            )
            masses: list[float] = []
            values: list[float] = []
            for size, theoretical, raw in zip(sizes, mz, intensity, strict=True):
                for ion in "by":
                    if len(theoretical[ion]) != size or len(raw[ion]) != size:
                        msg = "incorrect MS²PIP ion count"
                        raise ValueError(msg)
                    masses.extend(theoretical[ion])
                    values.extend(np.maximum(np.exp2(raw[ion]) - 0.001, 0))
            return np.column_stack((masses, values))

        yield infer

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        sequences: list[str] = []
        for p, row in zip(peptides, rows, strict=True):
            # Match the four-decimal shifts used by MS²PIP 4.2.0.
            seq = "".join(
                aa + (f"[{SHIFTS[p.mods[j]]:+.4f}]" if j in p.mods else "")
                for j, aa in enumerate(p.sequence)
            )
            sequences.append(f"{seq}/{row['charge']}")
        counts = [len(p.sequence) - 1 for p in peptides]
        masses, values = infer(sequences=np.asarray(sequences), counts=np.asarray(counts)).T
        indices = np.repeat(np.arange(len(rows)), np.asarray(counts) * 2)
        labels = [f"{ion}{j + 1}+1" for size in counts for ion in "by" for j in range(size)]
        if not (np.isfinite(values).all() and np.isfinite(masses).all() and np.min(masses) > 0):
            msg = "invalid MS²PIP spectrum"
            raise ValueError(msg)
        return pa.Table.from_pydict(
            {
                "id": ids.take(indices),
                "nce": pa.nulls(len(indices), type=pa.float64()),
                "annotation": labels,
                "mz": pa.array(masses, pa.float64()),
                "intensity": pa.array(values, pa.float32()),
            }
        )
