# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""AlphaPeptDeep v3 generic weights loaded directly from one verified local ZIP."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pyarrow as pa

from ._koina.fragment_mz import get_fragments
from .compomics import validate_mobility
from .core import IonLayout, check_charge, check_nce, spectrum
from .ptm import mass_sequence

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from numpy.typing import NDArray

    from peptide_predictors.core import Peptide


def _data(peptides: list[Peptide], rows: list[dict[str, Any]]) -> Any:
    import pandas as pd

    names = {4: "Carbamidomethyl", 35: "Oxidation", 21: "Phospho", 1: "Acetyl"}
    data: list[dict[str, Any]] = []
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
    """Adapt the generic AlphaPeptDeep retention time checkpoint."""

    name = "alphapeptdeep"
    sort_by_length_above = 0
    fields = ()
    metadata: ClassVar[dict[str, str]] = {"scale": "AlphaPeptDeep normalized RT"}
    kind = "rt"

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:  # noqa: ARG002 - shared adapter signature
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(
            max_length=60,
            mods={("C", 4), ("M", 35), ("S", 21), ("T", 21), ("Y", 21), ("K", 1)},
            nterm={1},
            require_cam=False,
        )

    def _model(self) -> Any:
        from peptdeep.model.rt import AlphaRTModel

        return AlphaRTModel(device="cpu")

    @contextmanager
    def open(self, path: Path) -> Generator[Callable[..., Any]]:
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        model = self._model()
        model.load(str(path), model_path_in_zip=f"generic/{self.kind}.pth")
        yield model.predict

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        df = infer(_data(peptides, rows))
        values = df["rt_pred"].to_numpy()
        if not np.isfinite(values).all():
            msg = "invalid AlphaPeptDeep RT"
            raise ValueError(msg)
        return pa.Table.from_pydict({"id": ids, "rt": values})


class AlphaIM(AlphaRT):
    """Convert predicted collision cross sections to inverse mobility."""

    kind = "ccs"
    fields = ("charge", "precursor_mz")
    metadata: ClassVar[dict[str, str]] = {
        "ccs_unit": "Å²",
        "predicted_im_unit": "V s cm^-2",
        "mobility": "1/K0",
        "conversion": "AlphaBase Bruker",
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        super().validate(p, row)
        validate_mobility(row)

    def _model(self) -> Any:
        from peptdeep.model.ccs import AlphaCCSModel

        return AlphaCCSModel(device="cpu")

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        from peptdeep.model.ccs import ccs_to_mobility_pred_df

        df = ccs_to_mobility_pred_df(infer(_data(peptides, rows)))
        values = df[["ccs_pred", "mobility_pred"]].to_numpy()
        if not (np.isfinite(values) & (values > 0)).all():
            msg = "invalid AlphaPeptDeep mobility prediction"
            raise ValueError(msg)
        return pa.Table.from_pydict(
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
    """Map AlphaPeptDeep fragment offsets to charged b and y ions."""

    kind = "ms2"
    fields = ("charge", "nce", "instrument")
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "native linear intensity",
        "ions": "b/y +1,+2 without neutral losses",
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        super().validate(p, row)
        check_charge(row["charge"], 6)
        check_nce(row["nce"])
        if row["instrument"] not in _INSTRUMENT_KEYS:
            msg = "unsupported AlphaPeptDeep instrument"
            raise ValueError(msg)

    def _model(self) -> Any:
        from peptdeep.model.ms2 import pDeepModel

        return pDeepModel(device="cpu")

    def intensities(
        self, infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]]
    ) -> NDArray[Any]:
        """Predict normalized intensities in network column order."""
        df = _data(peptides, rows)
        peaks = infer(df)
        # The model normalizes across intact and modification-loss channels.
        # At one NCE only a loss may be positive. Keep the predicted zero intact
        # intensities for the fit, without mislabelling losses as intact ions.
        start = df["frag_start_idx"].to_numpy(dtype=np.intp)
        stop = df["frag_stop_idx"].to_numpy(dtype=np.intp)
        widths = df["nAA"].to_numpy(dtype=np.intp) - 1
        if not np.array_equal(stop - start, widths) or not np.array_equal(
            np.r_[start, len(peaks)], np.r_[0, stop]
        ):
            msg = "invalid AlphaPeptDeep fragment offsets"
            raise ValueError(msg)
        native = peaks.to_numpy()
        maximum = np.maximum.reduceat(native.max(axis=1), start)
        invalid = (~np.isfinite(native) | (native < 0)).any(axis=1)
        bad = np.logical_or.reduceat(invalid, start) | (maximum <= 0)
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            msg = (
                f"invalid or empty AlphaPeptDeep spectrum for id={rows[i]['id']!r}, "
                f"peptidoform={rows[i]['peptidoform']}, charge={rows[i]['charge']}, "
                f"NCE={rows[i]['nce']}"
            )
            raise ValueError(msg)

        # Gather each channel once per batch. y ordinals run backwards within
        # each precursor, including in mixed-length and single-charge batches.
        n = int(widths.max())
        offset = np.arange(n)
        inside = offset < widths[:, None]
        index = np.where(inside, offset, 0)
        b = start[:, None] + index
        y_index = stop[:, None] - 1 - index
        y = np.stack(
            [
                peaks[f"{ion}_z{z}"].to_numpy()[ix]
                for ion, ix in (("b", b), ("y", y_index))
                for z in (1, 2)
            ],
            axis=1,
        ).reshape(len(rows), 2, 2, n)
        return y.reshape(len(rows), -1)

    def layout(self, peptides: list[Peptide], rows: list[dict[str, Any]]) -> IonLayout:
        """Map the model's output columns to the common library layout."""
        widths = np.array([len(p.sequence) - 1 for p in peptides])
        n = int(widths.max())
        inside = np.arange(n) < widths[:, None]
        charges = np.array([r["charge"] for r in rows])
        allowed = np.arange(1, 3) <= charges[:, None]
        valid = np.broadcast_to(
            inside[:, None, None, :] & allowed[:, None, :, None], (len(rows), 2, 2, n)
        )
        labels = np.array([f"{ion}{j + 1}+{k}" for ion in "by" for k in (1, 2) for j in range(n)])
        mz = get_fragments([mass_sequence(p) for p in peptides], [1, 2], ["b", "y"])[:, :, :, :n]
        shape = (len(rows), labels.size)
        return IonLayout(np.broadcast_to(labels, shape), mz.reshape(shape), valid.reshape(shape))

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        y = self.intensities(infer, peptides, rows)
        ions = self.layout(peptides, rows)
        out = spectrum(ids, rows, ions.labels, ions.mz, y, ions.valid)
        return out.append_column(
            "instrument", pa.array([r["instrument"] for r in rows]).take(np.nonzero(ions.valid)[0])
        )
