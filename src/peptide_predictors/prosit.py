"""CPU inference for the frozen HCD graph and the unmodified timsTOF SavedModel."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ._koina import fragment_mz, ions, masking, rt
from .core import OXIDATION, check_charge, check_nce, spectrum
from .model_runtime import TensorFlowCPU

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    import pyarrow as pa
    from numpy.typing import NDArray

    from peptide_predictors.core import Peptide


class Prosit(TensorFlowCPU):
    """Encode precursors and mask impossible peaks for classic Prosit models."""

    fields = ("charge", "nce")
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "base peak after charge and length masking"
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(max_length=30)
        check_charge(row["charge"], 6)
        check_nce(row["nce"])

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        x = np.zeros((len(rows), 30), dtype=np.int32)
        seqs: list[str] = []
        for j, p in enumerate(peptides):
            x[j, : len(p.sequence)] = [
                21 if p.mods.get(i) == OXIDATION else rt.amino_acids[aa]
                for i, aa in enumerate(p.sequence)
            ]
            # Signed deltas keep Pyteomics offline, even with an empty UniMod cache.
            seqs.append(
                rows[j]["peptidoform"]
                .replace("[UNIMOD:4]", "[+57.021464]")
                .replace("[UNIMOD:35]", "[+15.994915]")
            )
        charge = np.eye(6, dtype=np.float32)[[r["charge"] - 1 for r in rows]]
        energy = np.array([[r["nce"]] for r in rows], dtype=np.float32) / 100
        raw = infer(peptides_in=x, precursor_charge_in=charge, collision_energy_in=energy)
        mask = masking.create_masking(charge, [len(p.sequence) for p in peptides])
        if not np.isfinite(raw).all():
            msg = "non-finite Prosit intensity"
            raise ValueError(msg)
        y = masking.apply_masking(raw, mask)
        mz = fragment_mz.get_fragments(seqs, [1, 2, 3], ["y", "b"])
        mz = mz[:, :, :, :29].transpose(0, 3, 1, 2).reshape(-1, 174)
        labels = np.broadcast_to(ions.gen_annotation(), y.shape)
        return spectrum(ids, rows, labels, mz, y, np.isfinite(mask))


class PrositHCD(Prosit):
    """Evaluate the frozen HCD graph on CPU."""

    name = "prosit-2020-hcd"

    @staticmethod
    @contextmanager
    def network(path: Path) -> Generator[Callable[..., Any]]:
        """Open the local model and expose its batch inference callable."""
        import tensorflow as tf

        graphdef = tf.compat.v1.GraphDef()
        graphdef.ParseFromString(path.read_bytes())
        g = tf.Graph()
        with g.as_default(), tf.device("/CPU:0"):
            tf.import_graph_def(graphdef, name="")
        with tf.compat.v1.Session(
            graph=g, config=tf.compat.v1.ConfigProto(device_count={"GPU": 0})
        ) as sess:

            def predict(**features: NDArray[Any]) -> NDArray[Any]:
                return sess.run("out/Reshape:0", {k + ":0": v for k, v in features.items()})

            yield predict


class PrositTOF(Prosit):
    """Run the timsTOF SavedModel through its serving signature."""

    name = "prosit-2023-timstof"

    @staticmethod
    @contextmanager
    def network(path: Path) -> Generator[Callable[..., Any]]:
        """Open the local model and expose its batch inference callable."""
        import tensorflow as tf

        with tf.device("/CPU:0"):
            model = tf.saved_model.load(str(path))
            fn = model.signatures["serving_default"]

            def predict(**features: NDArray[Any]) -> NDArray[Any]:
                return fn(**{k: tf.convert_to_tensor(v) for k, v in features.items()})[
                    "out"
                ].numpy()

            yield predict
