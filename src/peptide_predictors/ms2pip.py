"""MS²PIP 4.2.0 HCD2021 using verified XGBoost files on disk."""

import os
from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import pyarrow as pa

from .core import check_charge
from .model_runtime import isolated
from .ptm import SHIFTS


class MS2PIP:
    name = "ms2pip-hcd2021"
    sort_by_length_above = 0
    fields = ("charge",)
    metadata: ClassVar[dict] = {
        "normalization": "linear max(0, 2**log2_intensity - 0.001)",
        "energy": "model default, not NCE-conditioned",
    }

    def validate(self, p, row):
        p.validate(max_length=100, require_cam=False)
        if len(p.sequence) < 4:
            raise ValueError("expected at least 4 residues")
        check_charge(row["charge"], 6)

    def open(self, path):
        # XGBoost and PyTorch can load conflicting OpenMP libraries on macOS.
        # A fresh process also applies the DMatrix thread limit before import.
        return isolated(self.name, path)

    @staticmethod
    @contextmanager
    def network(path):
        from ms2pip._utils.xgb_models import load_xgb_models, predict_intensities
        from ms2pip.constants import MODELS
        from ms2pip.core import NUM_FEATURES
        from ms2rescore_rs import ms2pip_compute_features, ms2pip_compute_theoretical_mz

        # The high-level batch API can download files and rechecks nearly 1 GB
        # per batch. The registry already verified these exact files once.
        spec = MODELS["HCD2021"]
        threads = int(os.environ.get("OMP_NUM_THREADS", "1"))
        weights = load_xgb_models(spec, path, threads)

        def infer(sequences, counts):
            sequences = sequences.tolist()
            counts = counts.tolist()
            mz = ms2pip_compute_theoretical_mz(
                sequences, ["b", "y"], spec["fragmentation"], "monoisotopic"
            )
            blocks = ms2pip_compute_features(sequences)
            matrix = np.concatenate([b.reshape(-1, NUM_FEATURES) for b in blocks])
            intensity = predict_intensities(
                matrix, counts, spec, path, processes=threads, xgb_models=weights
            )
            masses, values = [], []
            for size, theoretical, raw in zip(counts, mz, intensity, strict=True):
                for ion in "by":
                    if len(theoretical[ion]) != size or len(raw[ion]) != size:
                        raise ValueError("incorrect MS²PIP ion count")
                    masses.extend(theoretical[ion])
                    values.extend(np.maximum(np.exp2(raw[ion]) - 0.001, 0))
            return np.column_stack((masses, values))

        yield infer

    def predict(self, infer, peptides, rows, ids):
        sequences = []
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
            raise ValueError("invalid MS²PIP spectrum")
        return pa.table(
            {
                "id": ids.take(indices),
                "nce": pa.nulls(len(indices), type=pa.float64()),
                "annotation": labels,
                "mz": pa.array(masses, pa.float64()),
                "intensity": pa.array(values, pa.float32()),
            }
        )
