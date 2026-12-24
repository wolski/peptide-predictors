"""CPU adapters for DeepLC and IM2Deep. Only public UniMod tokens with known compositions."""

import math
from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import pyarrow as pa

from .core import STANDARD_MODS, Peptide, check_charge

MODS = STANDARD_MODS | {("S", 21), ("T", 21), ("Y", 21), ("K", 1), ("N", 7), ("Q", 7), ("K", 121)}
CPU = {"device": "cpu"}


def _validate(p):
    p.validate(max_length=60, mods=MODS, nterm={1}, require_cam=False)


def _psms(rows, *, reference=False):
    from psm_utils import PSM, PSMList

    return PSMList(
        psm_list=[
            PSM(
                peptidoform=r["peptidoform"] if reference else f"{r['peptidoform']}/{r['charge']}",
                spectrum_id=str(i),
                retention_time=r["rt_minutes"] if reference else None,
            )
            for i, r in enumerate(rows)
        ]
    )


def _reference(table):
    if not isinstance(table, pa.Table) or any(
        table.column_names.count(c) != 1 for c in ("peptidoform", "rt_minutes")
    ):
        raise ValueError("calibration requires peptidoform and rt_minutes")
    rows = table.select(["peptidoform", "rt_minutes"]).to_pylist()
    for idx, row in enumerate(rows, 1):
        try:
            _validate(Peptide.parse(row["peptidoform"]))
            value = row["rt_minutes"]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError("expected finite nonnegative rt_minutes")
        except ValueError as e:
            raise ValueError(f"calibration row {idx}: {e}") from e
    if len({r["rt_minutes"] for r in rows}) < 2 or len({r["peptidoform"] for r in rows}) < 2:
        raise ValueError("calibration needs distinct peptides and retention times")
    return rows


class DeepLC:
    name = "deeplc"
    fields = ()

    def __init__(self, calibration=None):
        self.reference = None if calibration is None else _reference(calibration)
        self.metadata = {"scale": "DeepLC uncalibrated", "setup": "PXD005573_mcp"}
        if self.reference:
            self.metadata = {
                "scale": "minutes",
                "calibration": "DeepLC multi-head ridge",
                "reference_rows": str(len(self.reference)),
            }

    def validate(self, p, row):
        _validate(p)

    @contextmanager
    def open(self, path):
        import deeplc
        from deeplc import _model_ops

        model = _model_ops.load_model(path, device="cpu")
        if self.reference:
            refs = _psms(self.reference, reference=True)
            fitted = deeplc.calibrate(refs, model=model, predict_kwargs=CPU)
            yield lambda seq: deeplc.predict_and_calibrate(
                seq, psm_list_reference=refs, model=model, calibration=fitted, predict_kwargs=CPU
            )
        else:
            yield lambda seq: deeplc.predict(seq, model=model, predict_kwargs=CPU)

    def predict(self, infer, peptides, rows, ids):
        result = np.asarray(infer([r["peptidoform"] for r in rows])).reshape(-1)
        if len(result) != len(rows) or not np.isfinite(result).all():
            raise ValueError("invalid DeepLC prediction")
        return pa.table({"id": ids, "rt": result})


def validate_mobility(row):
    check_charge(row["charge"], 6)
    mz = row["precursor_mz"]
    if type(mz) not in (int, float) or not math.isfinite(mz) or mz <= 0:
        raise ValueError("expected positive finite precursor_mz")


class IM2Deep:
    name = "im2deep"
    fields = ("charge", "precursor_mz")
    metadata: ClassVar[dict[str, str]] = {
        "ccs_unit": "Å²",
        "predicted_im_unit": "V s cm^-2",
        "mobility": "1/K0",
        "gas": "N2",
        "conformer": "single",
    }

    def validate(self, p, row):
        _validate(p)
        validate_mobility(row)

    @staticmethod
    @contextmanager
    def open(path):
        import im2deep

        yield lambda psms: im2deep.predict(psms, model=path, predict_kwargs=CPU)

    def predict(self, infer, peptides, rows, ids):
        import im2deep

        ccs = np.asarray(infer(_psms(rows)), dtype=np.float64).reshape(-1)
        if len(ccs) != len(rows) or not np.all(np.isfinite(ccs) & (ccs > 0)):
            raise ValueError("invalid IM2Deep CCS prediction")
        mz = np.array([r["precursor_mz"] for r in rows], dtype=np.float64)
        charge = np.array([r["charge"] for r in rows], dtype=np.int64)
        im = np.asarray(im2deep.ccs2im(ccs, mz, charge), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(im) & (im > 0)):
            raise ValueError("invalid IM2Deep inverse mobility")
        return pa.table({"id": ids, "ccs": ccs.astype(np.float32), "predicted_im": im})
