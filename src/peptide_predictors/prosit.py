"""CPU inference for the frozen HCD graph and the unmodified timsTOF SavedModel."""

from contextlib import contextmanager
from typing import ClassVar

import numpy as np

from ._koina import fragment_mz, ions, masking, rt
from .core import check_charge, check_nce, spectrum
from .model_runtime import TensorFlowCPU


class Prosit(TensorFlowCPU):
    fields = ("charge", "nce")
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "base peak after charge and length masking"
    }

    def validate(self, p, row):
        p.validate(max_length=30)
        check_charge(row["charge"], 6)
        check_nce(row["nce"])

    def predict(self, infer, peptides, rows, ids):
        x = np.zeros((len(rows), 30), dtype=np.int32)
        seqs = []
        for j, p in enumerate(peptides):
            x[j, : len(p.sequence)] = [
                21 if p.mods.get(i) == 35 else rt.amino_acids[aa] for i, aa in enumerate(p.sequence)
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
            raise ValueError("non-finite Prosit intensity")
        y = masking.apply_masking(raw, mask)
        mz = fragment_mz.get_fragments(seqs, [1, 2, 3], ["y", "b"])
        mz = mz[:, :, :, :29].transpose(0, 3, 1, 2).reshape(-1, 174)
        labels = np.broadcast_to(ions.gen_annotation(), y.shape)
        return spectrum(ids, rows, labels, mz, y, np.isfinite(mask))


class PrositHCD(Prosit):
    name = "prosit-2020-hcd"

    @staticmethod
    @contextmanager
    def network(path):
        import tensorflow as tf

        graphdef = tf.compat.v1.GraphDef()
        graphdef.ParseFromString(path.read_bytes())
        g = tf.Graph()
        with g.as_default(), tf.device("/CPU:0"):
            tf.import_graph_def(graphdef, name="")
        with tf.compat.v1.Session(
            graph=g, config=tf.compat.v1.ConfigProto(device_count={"GPU": 0})
        ) as sess:

            def predict(**features):
                return sess.run("out/Reshape:0", {k + ":0": v for k, v in features.items()})

            yield predict


class PrositTOF(Prosit):
    name = "prosit-2023-timstof"

    @staticmethod
    @contextmanager
    def network(path):
        import tensorflow as tf

        with tf.device("/CPU:0"):
            model = tf.saved_model.load(str(path))
            fn = model.signatures["serving_default"]

            def predict(**features):
                return fn(**{k: tf.convert_to_tensor(v) for k, v in features.items()})[
                    "out"
                ].numpy()

            yield predict
