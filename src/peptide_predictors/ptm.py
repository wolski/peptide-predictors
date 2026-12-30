# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Prosit PTM encoders and direct CPU SavedModel inference.

The residue codes and the gain/loss counts in _koina/data/ptm.json are adapted
from wilhelm-lab/koina d1761699 under Apache-2.0. Counts are H,C,N,O,P,S.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa

from ._koina import fragment_mz, ions, masking, rt
from .core import STANDARD_MODS, IonLayout, check_charge, check_nce, spectrum
from .model_runtime import TensorFlowCPU
from .registry import MODELS

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from numpy.typing import NDArray

    from peptide_predictors.core import Peptide

COUNTS = json.loads((Path(__file__).parent / "_koina/data/ptm.json").read_text(encoding="utf-8"))
MODS = {(k[0], int(k[2:])) for k in COUNTS if not k.startswith("_")}
NTERM = {int(k[1:]) for k in COUNTS if k.startswith("_")}
SHIFTS = {int(k.split("_")[1]): v[0] for k, v in COUNTS.items()}
SHIFTS[2114] = 72.021129
INSTRUMENTS = {"LUMOS": 0, "ASTRAL": 1, "ECLIPSE": 2}
METHODS = {"HCD": 2, "CID": 1}


def mass_sequence(p: Peptide) -> str:
    """Use signed monoisotopic shifts so Pyteomics never needs a vocabulary server."""

    def shift(m: int) -> str:
        return f"[{SHIFTS[m]:+.6f}]"

    prefix = shift(p.nterm) + "-" if p.nterm else ""
    return prefix + "".join(
        a + (shift(p.mods[i]) if i in p.mods else "") for i, a in enumerate(p.sequence)
    )


def encode(
    peptides: list[Peptide], length: int = 32
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Return residue tokens and elemental gain and loss tensors."""
    tokens = np.zeros((len(peptides), length), np.int64)
    gain = np.zeros((*tokens.shape, 6), np.int64)
    loss = np.zeros_like(gain)
    for i, p in enumerate(peptides):
        tokens[i, 0] = 21
        tokens[i, len(p.sequence) + 1] = 22
        tokens[i, 1 : len(p.sequence) + 1] = [rt.amino_acids[a] for a in p.sequence]
        if p.nterm:
            _, gain[i, 0], loss[i, 0] = COUNTS[f"_{p.nterm}"]
        for j, m in p.mods.items():
            _, gain[i, j + 1], loss[i, j + 1] = COUNTS[f"{p.sequence[j]}_{m}"]
    return tokens, gain, loss


def _label_tokens(peptides: list[Peptide]) -> NDArray[Any]:
    tokens = np.zeros((len(peptides), 32), np.int64)
    for i, p in enumerate(peptides):
        tokens[i, 0] = 25 if p.nterm else 21
        tokens[i, len(p.sequence) + 1] = 22
        for j, aa in enumerate(p.sequence):
            tokens[i, j + 1] = {35: 23, 2114: 24}.get(p.mods.get(j, 0), rt.amino_acids[aa])
    return tokens


class PrositPTM(TensorFlowCPU):
    """Encode residue changes and evaluate a modification-aware Prosit model."""

    def __init__(self, name: str) -> None:
        """Resolve the encoder and prediction task from the registry."""
        self.name = name
        spec = MODELS[name]
        self.is_rt = "rt" in spec["tasks"]
        self.lac = spec["encoder"] == "lactylation"
        self.encoder_output = spec.get("encoder_output")
        self.tokenized = spec["encoder"] != "atom-counts"
        self.fields = () if self.is_rt else ("charge", "nce", "fragmentation")
        if self.lac and not self.is_rt:
            self.fields += ("instrument",)
        self.metadata = (
            {"scale": "iRT"}
            if self.is_rt
            else {"normalization": "base peak after charge and length masking"}
        )

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        if self.tokenized:
            # The ptm2 encoder uses a private 9990 label without a public mass definition.
            p.validate(
                max_length=30,
                mods=STANDARD_MODS | ({("K", 2114)} if self.lac else set()),
                nterm={2114} if self.lac else (),
            )
        else:
            p.validate(max_length=30, mods=MODS, nterm=NTERM, require_cam=False)
        if not self.is_rt:
            check_charge(row["charge"], 6)
            check_nce(row["nce"])
            if row["fragmentation"] not in METHODS:
                msg = "fragmentation must be HCD or CID"
                raise ValueError(msg)
            if self.lac and str(row["instrument"]).upper() not in INSTRUMENTS:
                msg = "expected Lumos, Astral or Eclipse"
                raise ValueError(msg)

    @contextmanager
    def network(self, path: Path) -> Generator[Callable[..., Any]]:
        """Open the local model and expose its batch inference callable."""
        import tensorflow as tf

        if self.tokenized:
            # Reload the serving graph directly. These legacy checkpoints contain
            # training optimizer slots that TF2 cannot revive as Python objects.
            graph = tf.Graph()
            config = tf.compat.v1.ConfigProto(device_count={"GPU": 0}, allow_soft_placement=True)
            with (
                graph.as_default(),
                tf.device("/CPU:0"),
                tf.compat.v1.Session(graph=graph, config=config) as session,
            ):
                meta = tf.compat.v1.saved_model.loader.load(session, ["serve"], str(path))
                signature = meta.signature_def["serving_default"]
                inputs = {k: graph.get_tensor_by_name(v.name) for k, v in signature.inputs.items()}
                (output,) = signature.outputs.values()

                def evaluate(**features: NDArray[Any]) -> NDArray[Any]:
                    if inputs.keys() != features.keys():
                        msg = f"incorrect PTM inputs, expected {list(inputs)}"
                        raise ValueError(msg)
                    return session.run(
                        output.name,
                        {
                            inputs[k]: x.astype(inputs[k].dtype.as_numpy_dtype)
                            for k, x in features.items()
                        },
                    )

                yield evaluate
            return
        with tf.device("/CPU:0"):
            model = tf.saved_model.load(str(path))
            fn = model.signatures["serving_default"]
            spec = fn.structured_input_signature[1]

            def infer(**features: NDArray[Any]) -> NDArray[Any]:
                if spec.keys() != features.keys():
                    msg = f"incorrect PTM inputs, expected {list(spec)}"
                    raise ValueError(msg)
                (out,) = fn(
                    **{k: tf.convert_to_tensor(x, dtype=spec[k].dtype) for k, x in features.items()}
                ).values()
                return out.numpy()

            yield infer

    @staticmethod
    def frozen(path: Path) -> tuple[Any, dict[str, str], str]:
        """Return the graph with its weights as constants, and its input and output names."""
        import tensorflow as tf

        convert: Any = import_module("tensorflow.python.framework.convert_to_constants")

        # The signature holds only weak references to the variables of the loaded model.
        model = tf.saved_model.load(str(path))
        function = convert.convert_variables_to_constants_v2(model.signatures["serving_default"])
        graph = function.graph.as_graph_def()
        nodes = {n.name: n for n in graph.node}
        output = function.outputs[0].name.split(":")[0]
        # The final Identity waits for every input through control edges. Read what it copies.
        while nodes[output].op == "Identity":
            output = nodes[output].input[0].split(":")[0]
        return graph, {t.name.split(":")[0]: t.name for t in function.inputs}, output + ":0"

    def features(
        self, peptides: list[Peptide], rows: list[dict[str, Any]]
    ) -> dict[str, NDArray[Any]]:
        """Build the named tensors for the selected Prosit signature."""
        if self.tokenized:
            features = {("input_1" if self.is_rt else "modified_sequence"): _label_tokens(peptides)}
        else:
            tokens, gain, loss = encode(peptides)
            features = {"modified_sequence": tokens, "mod_gain": gain + 1, "mod_loss": loss + 1}
        if not self.is_rt:
            features.update(
                precursor_charge_onehot=np.eye(6, dtype=np.int64)[[r["charge"] - 1 for r in rows]],
                collision_energy_aligned_normed=np.array([r["nce"] for r in rows], np.float32)
                / 100,
                method_nbr=np.array([METHODS[r["fragmentation"]] for r in rows]),
            )
            if self.lac:
                features["instrument_type"] = np.array(
                    [INSTRUMENTS[r["instrument"].upper()] for r in rows]
                )
        return features

    def intensities(
        self, infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]]
    ) -> NDArray[Any]:
        """Predict normalized intensities in network column order."""
        features = self.features(peptides, rows)
        raw = infer(**features)
        if not np.isfinite(raw).all():
            msg = "nonfinite Prosit output"
            raise ValueError(msg)
        if self.is_rt:
            return raw.reshape(-1)
        mask = masking.create_masking(
            features["precursor_charge_onehot"], [len(p.sequence) for p in peptides]
        )
        return masking.apply_masking(raw, mask)

    def layout(self, peptides: list[Peptide], rows: list[dict[str, Any]]) -> IonLayout:
        """Map the model's output columns to the common library layout."""
        mask = masking.create_masking(
            np.eye(6)[[r["charge"] - 1 for r in rows]], [len(p.sequence) for p in peptides]
        )
        mz = fragment_mz.get_fragments([mass_sequence(p) for p in peptides], [1, 2, 3], ["y", "b"])
        mz = mz[:, :, :, :29].transpose(0, 3, 1, 2).reshape(-1, 174)
        return IonLayout(np.broadcast_to(ions.gen_annotation(), mz.shape), mz, np.isfinite(mask))

    def predict(
        self,
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        ids: pa.Array[Any] | pa.ChunkedArray[Any],
    ) -> pa.Table:
        """Return the batch predictions in input order as an Arrow table."""
        y = self.intensities(infer, peptides, rows)
        if self.is_rt:
            return pa.Table.from_pydict({"id": ids, "rt": y})
        layout = self.layout(peptides, rows)
        output = spectrum(ids, rows, layout.labels, layout.mz, y, layout.valid)
        indices = np.nonzero(layout.valid)[0]
        for field in self.fields[2:]:
            output = output.append_column(field, pa.array([r[field] for r in rows]).take(indices))
        return output
