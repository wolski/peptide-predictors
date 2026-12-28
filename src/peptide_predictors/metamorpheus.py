"""CPU inference from the Smith Lab's TorchSharp state dictionary.

Architecture and normalization follow mzLib PredictionClients/LocalModels,
PrositNetwork.cs and Prosit2026MetaMorpheusPTM.cs (see docs/models.md).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar

import numpy as np
import pyarrow as pa

from ._koina.fragment_mz import get_fragments
from .core import IonLayout, check_charge, check_nce, spectrum
from .ptm import METHODS, MODS, NTERM, encode, mass_sequence

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from numpy.typing import NDArray

    from peptide_predictors.core import Peptide


_CONTINUATION_BIT = 0x80
_FLOAT32_CODE = 6


def _integer(f: BinaryIO) -> int:
    """Read a nonnegative .NET 7-bit encoded integer."""
    value = 0
    for offset in range(0, 35, 7):
        x = f.read(1)
        if not x:
            msg = "incomplete TorchSharp header"
            raise ValueError(msg)
        value |= (x[0] & 127) << offset
        if x[0] < _CONTINUATION_BIT:
            return value
    msg = "invalid TorchSharp header"
    raise ValueError(msg)


def _network() -> Any:
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(26, 16)
            self.modification = nn.Linear(12, 16)
            self.adapter1 = nn.Linear(28, 64)
            self.adapter2 = nn.Linear(64, 16)
            self.encoder1 = nn.GRU(32, 256, batch_first=True, bidirectional=True)
            self.encoder2 = nn.GRU(512, 512, batch_first=True)
            self.attention_weight = nn.Parameter(torch.zeros(512))
            self.attention_bias = nn.Parameter(torch.zeros(52))
            self.metadata = nn.Linear(8, 512)
            self.decoder = nn.GRU(512, 512, batch_first=True)
            self.decoder_attention = nn.Linear(49, 49)
            self.output = nn.Linear(512, 6)

        def forward(self, tokens: Any, counts: Any, settings: Any) -> Any:
            residues = self.embedding(tokens)
            delta = self.adapter2(self.adapter1(torch.cat((residues, counts), -1)).relu())
            mods = self.modification(counts) + delta * counts.ne(0).any(-1, keepdim=True)
            x, _ = self.encoder1(torch.cat((residues, mods), -1))
            x, _ = self.encoder2(x)
            weights = torch.tanh(
                x @ self.attention_weight + self.attention_bias[: tokens.shape[1]]
            ).exp()
            weights = weights / (weights.sum(1, keepdim=True) + 1e-7)
            context = (x * weights.unsqueeze(-1)).sum(1) * self.metadata(settings)
            n = tokens.shape[1] - 3
            decoded, _ = self.decoder(context[:, None, :].expand(-1, n, -1))
            layer = self.decoder_attention
            scores = nn.functional.linear(
                decoded.transpose(1, 2), layer.weight[:n, :n], layer.bias[:n]
            )
            # Negative leaky-ReLU outputs are clamped to zero in mzLib's spectrum.
            return self.output(decoded * scores.softmax(-1).transpose(1, 2)).relu()

    return Network()


def _load(path: Path) -> Any:
    import torch

    net = _network()
    params = dict(net.named_parameters())
    with path.open("rb") as f, torch.no_grad():
        for _ in range(_integer(f)):
            key = f.read(_integer(f)).decode()
            param = params.pop(key)
            if (
                _integer(f) != _FLOAT32_CODE
                or tuple(_integer(f) for _ in range(_integer(f))) != param.shape
            ):
                msg = f"unexpected tensor for {key}"
                raise ValueError(msg)
            data = f.read(4 * param.numel())
            param.copy_(
                torch.from_numpy(np.frombuffer(data, dtype="<f4").copy()).reshape(param.shape)
            )
        if params or f.read(1):
            msg = "unexpected TorchSharp parameter count"
            raise ValueError(msg)
    return net.eval()


class MetaMorpheus:
    """Read the TorchSharp weights for the Prosit 2026 MetaMorpheus network."""

    name = "prosit-2026-metamorpheus"
    sort_by_length_above = 30
    fields = ("charge", "nce", "fragmentation")
    metadata: ClassVar[dict[str, str]] = {
        "normalization": "base peak after charge and length masking",
        "mz_source": "calculated from sequence",
    }

    def validate(self, p: Peptide, row: dict[str, Any]) -> None:
        """Reject unsupported modifications, peptide lengths or acquisition settings."""
        p.validate(max_length=50, mods=MODS, nterm=NTERM, require_cam=False)
        check_charge(row["charge"], 6)
        check_nce(row["nce"])
        if row["fragmentation"] not in METHODS:
            msg = "expected HCD or CID"
            raise ValueError(msg)

    @staticmethod
    @contextmanager
    def open(path: Path) -> Generator[Callable[..., Any]]:
        """Load the verified checkpoint for the lifetime of the prediction batches."""
        import torch

        with torch.inference_mode():
            yield _load(path)

    def intensities(
        self, infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]]
    ) -> NDArray[Any]:
        """Predict normalized intensities in network column order."""
        import torch

        lengths = np.array([len(p.sequence) for p in peptides], dtype=np.intp)
        pad = np.maximum(30, ((lengths + 9) // 10) * 10)
        n = int(pad.max()) - 1
        peaks = np.zeros((len(rows), n, 6), dtype=np.float32)
        charge = np.array([r["charge"] for r in rows])
        meta = np.column_stack(
            (
                [r["nce"] / 100 for r in rows],
                np.eye(6)[charge - 1],
                [METHODS[r["fragmentation"]] for r in rows],
            )
        ).astype(np.float32)
        for width in np.unique(pad):
            idx = np.flatnonzero(pad == width)
            tokens, gain, loss = encode([peptides[i] for i in idx], width + 2)
            counts = np.concatenate([gain, loss], axis=-1).astype(np.float32)
            peaks[idx, : width - 1] = infer(
                torch.from_numpy(tokens), torch.from_numpy(counts), torch.from_numpy(meta[idx])
            ).numpy()
        valid = np.logical_and(
            np.less(np.arange(n)[None, :, None], lengths[:, None, None] - 1),
            np.less(np.arange(6) % 3, charge[:, None, None]),
        )
        peaks[~valid] = 0
        maxima = peaks.max((1, 2), keepdims=True)
        peaks /= np.where(maxima == 0, 1, maxima)
        return peaks.reshape(len(rows), -1)

    def layout(self, peptides: list[Peptide], rows: list[dict[str, Any]]) -> IonLayout:
        """Map the model's output columns to the common library layout."""
        lengths = np.array([len(p.sequence) for p in peptides], dtype=np.intp)
        pad = np.maximum(30, ((lengths + 9) // 10) * 10)
        n = int(pad.max()) - 1
        charge = np.array([r["charge"] for r in rows])
        valid = np.logical_and(
            np.less(np.arange(n)[None, :, None], lengths[:, None, None] - 1),
            np.less(np.arange(6) % 3, charge[:, None, None]),
        )
        labels = np.array([f"{a}{i}+{z}" for i in range(1, n + 1) for a in "yb" for z in [1, 2, 3]])
        mz = get_fragments([mass_sequence(p) for p in peptides], [1, 2, 3], ["y", "b"])
        if mz.shape[-1] < n:
            mz = np.pad(mz, ((0, 0), (0, 0), (0, 0), (0, n - mz.shape[-1])))
        mz = mz[:, :, :, :n].transpose(0, 3, 1, 2).reshape(len(rows), -1)
        return IonLayout(np.broadcast_to(labels, mz.shape), mz, valid.reshape(mz.shape))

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
            "fragmentation",
            pa.array([r["fragmentation"] for r in rows]).take(np.nonzero(ions.valid)[0]),
        )
