# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""CPU adapters for DeepLC and IM2Deep. Only public UniMod tokens with known compositions."""

from __future__ import annotations

import math
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pyarrow as pa

from .core import STANDARD_MODS, Peptide, check_charge

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

MODS = STANDARD_MODS | {("S", 21), ("T", 21), ("Y", 21), ("K", 1), ("N", 7), ("Q", 7), ("K", 121)}
_MIN_REFERENCES = 2
CPU = {"device": "cpu"}


def _validate(p: Peptide) -> None:
    p.validate(max_length=60, mods=MODS, nterm={1}, require_cam=False)


def _psms(rows: list[dict[str, Any]], *, reference: bool = False) -> Any:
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


def _reference(table: object) -> list[dict[str, Any]]:
    if not isinstance(table, pa.Table) or any(
        table.column_names.count(c) != 1 for c in ("peptidoform", "rt_minutes")
    ):
        msg = "calibration requires peptidoform and rt_minutes"
        raise ValueError(msg)
    rows = table.select(["peptidoform", "rt_minutes"]).to_pylist()
    for idx, row in enumerate(rows, 1):
        try:
            _validate(Peptide.parse(row["peptidoform"]))
            value = row["rt_minutes"]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                msg = "expected finite nonnegative rt_minutes"
                raise ValueError(msg)
        except ValueError as e:
            msg = f"calibration row {idx}: {e}"
            raise ValueError(msg) from e
    if (
        len({r["rt_minutes"] for r in rows}) < _MIN_REFERENCES
        or len({r["peptidoform"] for r in rows}) < _MIN_REFERENCES
    ):
        msg = "calibration needs distinct peptides and retention times"
        raise ValueError(msg)
    return rows


class DeepLC:
    """Predict retention on the native scale or a supplied reference scale."""

    name = "deeplc"
    fields = ()

    def __init__(self, calibration: pa.Table | None = None) -> None:
        """Validate an optional retention reference and record the output scale."""
        self.reference = None if calibration is None else _reference(calibration)
        self.metadata = {"scale": "DeepLC uncalibrated", "setup": "PXD005573_mcp"}
        if self.reference:
            self.metadata = {
                "scale": "minutes",
                "calibration": "DeepLC multi-head ridge",
                "reference_rows": str(len(self.reference)),
            }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:  # noqa: ARG002 - shared adapter signature
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        _validate(p)

    @contextmanager
    def open(self, path: Path) -> Generator[Callable[..., Any]]:
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        import deeplc
        from deeplc import _model_ops  # pyright: ignore[reportPrivateUsage]

        model = _model_ops.load_model(path, device="cpu")
        if self.reference:
            refs = _psms(self.reference, reference=True)
            fitted = deeplc.calibrate(refs, model=model, predict_kwargs=CPU)
            yield partial(
                deeplc.predict_and_calibrate,
                psm_list_reference=refs,
                model=model,
                calibration=fitted,
                predict_kwargs=CPU,
            )
        else:
            yield partial(deeplc.predict, model=model, predict_kwargs=CPU)

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],  # noqa: ARG002 - shared adapter signature
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        result = np.asarray(infer([r["peptidoform"] for r in rows])).reshape(-1)
        if len(result) != len(rows) or not np.isfinite(result).all():
            msg = "invalid DeepLC prediction"
            raise ValueError(msg)
        return pa.Table.from_pydict({"id": ids, "rt": result})


def validate_mobility(row: dict[str, Any]) -> None:
    """Reject charges or precursor masses that cannot define mobility."""
    check_charge(row["charge"], 6)
    mz = row["precursor_mz"]
    if type(mz) not in (int, float) or not math.isfinite(mz) or mz <= 0:
        msg = "expected positive finite precursor_mz"
        raise ValueError(msg)


class IM2Deep:
    """Predict collision cross section and inverse reduced mobility on CPU."""

    name = "im2deep"
    fields = ("charge", "precursor_mz")
    metadata: ClassVar[dict[str, str]] = {
        "ccs_unit": "Å²",
        "predicted_im_unit": "V s cm^-2",
        "mobility": "1/K0",
        "gas": "N2",
        "conformer": "single",
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        _validate(p)
        validate_mobility(row)

    @staticmethod
    @contextmanager
    def open(path: Path) -> Generator[Callable[..., Any]]:
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        from im2deep import core as native

        # IM2Deep 2.0.2 calls load_from_checkpoint inside every public predict().
        # Keep the same pinned loader, dataset and inference loop for this whole task.
        ops = native._model_ops
        model = ops._get_architecture(multi=False).load_from_checkpoint(
            checkpoint_path=path,
            config=ops._get_model_config(multi=False),
            criterion=ops._get_loss_function(multi=False),
        )
        model.to("cpu")
        model.eval()

        def predict(psms: Any) -> Any:
            data = native.DeepLCDataset.from_psm_list(
                native.validate_psm_list(psms), add_ccs_features=True
            )
            loader = ops.DataLoader(data, batch_size=512, shuffle=False, num_workers=0)
            return ops._predict_loop(model, loader, "cpu").numpy()

        yield predict

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],  # noqa: ARG002 - shared adapter signature
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        import im2deep

        ccs = np.asarray(infer(_psms(rows)), dtype=np.float64).reshape(-1)
        if len(ccs) != len(rows) or not np.all(np.isfinite(ccs) & (ccs > 0)):
            msg = "invalid IM2Deep CCS prediction"
            raise ValueError(msg)
        mz = np.array([r["precursor_mz"] for r in rows], dtype=np.float64)
        charge = np.array([r["charge"] for r in rows], dtype=np.int64)
        im = np.asarray(im2deep.ccs2im(ccs, mz, charge), dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(im) & (im > 0)):
            msg = "invalid IM2Deep inverse mobility"
            raise ValueError(msg)
        return pa.Table.from_pydict({"id": ids, "ccs": ccs.astype(np.float32), "predicted_im": im})
