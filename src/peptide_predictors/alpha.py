"""AlphaPeptDeep v3 generic weights loaded directly from one verified local ZIP."""

from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import pyarrow as pa

from ._koina.fragment_mz import get_fragments
from .compomics import validate_mobility
from .core import check_charge, check_nce, spectrum
from .ptm import mass_sequence


def _data(peptides, rows):
    import pandas as pd

    names = {4: "Carbamidomethyl", 35: "Oxidation", 21: "Phospho", 1: "Acetyl"}
    data = []
    for p, r in zip(peptides, rows, strict=True):
        mods = {j + 1: f"{names[m]}@{p.sequence[j]}" for j, m in p.mods.items()}
        if p.nterm:
            mods[0] = "Acetyl@Any_N-term"
        data.append(
            {
                **r,
                "sequence": p.sequence,
                "nAA": len(p.sequence),
                "mods": ";".join(mods.values()),
                "mod_sites": ";".join(map(str, mods)),
            }
        )
    return pd.DataFrame(data)


class AlphaRT:
    name = "alphapeptdeep"
    sort_by_length_above = 0
    fields = ()
    metadata: ClassVar[dict] = {"scale": "AlphaPeptDeep normalized RT"}
    kind = "rt"

    def validate(self, p, row):
        p.validate(
            max_length=60,
            mods={("C", 4), ("M", 35), ("S", 21), ("T", 21), ("Y", 21), ("K", 1)},
            nterm={1},
            require_cam=False,
        )

    def _model(self):
        from peptdeep.model.rt import AlphaRTModel

        return AlphaRTModel(device="cpu")

    @contextmanager
    def open(self, path):
        model = self._model()
        model.load(str(path), model_path_in_zip=f"generic/{self.kind}.pth")
        yield model.predict

    def predict(self, infer, peptides, rows, ids):
        df = infer(_data(peptides, rows))
        values = df["rt_pred"].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("invalid AlphaPeptDeep RT")
        return pa.table({"id": ids, "rt": values})


class AlphaIM(AlphaRT):
    kind = "ccs"
    fields = ("charge", "precursor_mz")
    metadata: ClassVar[dict] = {
        "ccs_unit": "Å²",
        "predicted_im_unit": "V s cm^-2",
        "mobility": "1/K0",
        "conversion": "AlphaBase Bruker",
    }

    def validate(self, p, row):
        super().validate(p, row)
        validate_mobility(row)

    def _model(self):
        from peptdeep.model.ccs import AlphaCCSModel

        return AlphaCCSModel(device="cpu")

    def predict(self, infer, peptides, rows, ids):
        from peptdeep.model.ccs import ccs_to_mobility_pred_df

        df = ccs_to_mobility_pred_df(infer(_data(peptides, rows)))
        values = df[["ccs_pred", "mobility_pred"]].to_numpy()
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError("invalid AlphaPeptDeep mobility prediction")
        return pa.table(
            {
                "id": ids,
                "ccs": values[:, 0].astype(np.float32),
                "predicted_im": values[:, 1].astype(np.float64),
            }
        )


# Pinned peptdeep model_mgr.instrument_group keys. Validation also works without torch.
INSTRUMENTS = (
    "Lumos",
    "Astral",
    "timsTOF",
    "QE",
    "QEHFX",
    "Elite",
    "Velos",
    "Eclipse",
    "ThermoTOF",
    "SciexTOF",
    "Fusion",
    "OrbitrapTribrid",
    "ThermoTribrid",
    "QE+",
    "QEHF",
    "Exploris",
    "Exploris480",
)
_INSTRUMENT_KEYS = set(INSTRUMENTS) | {name.upper() for name in INSTRUMENTS}


class AlphaMS2(AlphaRT):
    kind = "ms2"
    fields = ("charge", "nce", "instrument")
    metadata: ClassVar[dict] = {
        "normalization": "native linear intensity",
        "ions": "b/y +1,+2 without neutral losses",
    }

    def validate(self, p, row):
        super().validate(p, row)
        check_charge(row["charge"], 6)
        check_nce(row["nce"])
        if row["instrument"] not in _INSTRUMENT_KEYS:
            raise ValueError("unsupported AlphaPeptDeep instrument")

    def _model(self):
        from peptdeep.model.ms2 import pDeepModel

        return pDeepModel(device="cpu")

    def predict(self, infer, peptides, rows, ids):
        df = _data(peptides, rows)
        peaks = infer(df)
        n = max(len(p.sequence) for p in peptides) - 1
        y = np.zeros((len(rows), 2, 2, n), np.float32)
        valid = np.zeros(y.shape, bool)
        for i, r in enumerate(df.itertuples()):
            fragments = peaks.iloc[r.frag_start_idx : r.frag_stop_idx]
            width = r.nAA - 1
            for j, ion in enumerate("by"):
                for k in range(min(2, r.charge)):
                    values = fragments[f"{ion}_z{k + 1}"].to_numpy()
                    y[i, j, k, :width] = values if ion == "b" else values[::-1]
                    valid[i, j, k, :width] = True
        if not np.all(np.max(y, axis=(1, 2, 3)) > 0):
            raise ValueError("AlphaPeptDeep returned an empty b/y spectrum")
        labels = np.array([f"{ion}{j + 1}+{k}" for ion in "by" for k in (1, 2) for j in range(n)])
        mz = get_fragments([mass_sequence(p) for p in peptides], [1, 2], ["b", "y"])[:, :, :, :n]
        shape = (len(rows), -1)
        out = spectrum(
            ids,
            rows,
            np.broadcast_to(labels, (len(rows), labels.size)),
            mz.reshape(shape),
            y.reshape(shape),
            valid.reshape(shape),
        )
        return out.append_column(
            "instrument", pa.array([r["instrument"] for r in rows]).take(np.nonzero(valid)[0])
        )
