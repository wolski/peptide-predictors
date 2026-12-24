"""CPU inference from the Smith Lab's TorchSharp state dictionary.

Architecture and normalization follow mzLib PredictionClients/LocalModels,
PrositNetwork.cs and Prosit2026MetaMorpheusPTM.cs (see docs/models.md).
"""

from contextlib import contextmanager
from typing import ClassVar

import numpy as np
import pyarrow as pa

from ._koina.fragment_mz import get_fragments
from .core import check_charge, check_nce, spectrum
from .ptm import METHODS, MODS, NTERM, encode, mass_sequence


def _integer(f):
    """Read a nonnegative .NET 7-bit encoded integer."""
    value = 0
    for offset in range(0, 35, 7):
        x = f.read(1)
        if not x:
            raise ValueError("incomplete TorchSharp header")
        value |= (x[0] & 127) << offset
        if x[0] < 128:
            return value
    raise ValueError("invalid TorchSharp header")


def _network():
    import torch
    from torch import nn

    class Network(nn.Module):
        def __init__(self):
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

        def forward(self, tokens, counts, settings):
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


def _load(path):
    import torch

    net = _network()
    params = dict(net.named_parameters())
    with path.open("rb") as f, torch.no_grad():
        for _ in range(_integer(f)):
            key = f.read(_integer(f)).decode()
            param = params.pop(key)
            if _integer(f) != 6 or tuple(_integer(f) for _ in range(_integer(f))) != param.shape:
                raise ValueError(f"unexpected tensor for {key}")
            data = f.read(4 * param.numel())
            param.copy_(
                torch.from_numpy(np.frombuffer(data, dtype="<f4").copy()).reshape(param.shape)
            )
        if params or f.read(1):
            raise ValueError("unexpected TorchSharp parameter count")
    return net.eval()


class MetaMorpheus:
    name = "prosit-2026-metamorpheus"
    sort_by_length_above = 30
    fields = ("charge", "nce", "fragmentation")
    metadata: ClassVar[dict] = {
        "normalization": "base peak after charge and length masking",
        "mz_source": "calculated from sequence",
    }

    def validate(self, p, row):
        p.validate(max_length=50, mods=MODS, nterm=NTERM, require_cam=False)
        check_charge(row["charge"], 6)
        check_nce(row["nce"])
        if row["fragmentation"] not in METHODS:
            raise ValueError("expected HCD or CID")

    @staticmethod
    @contextmanager
    def open(path):
        import torch

        with torch.inference_mode():
            yield _load(path)

    def predict(self, infer, peptides, rows, ids):
        import torch

        lengths = np.array([len(p.sequence) for p in peptides])
        pad = np.maximum(30, ((lengths + 9) // 10) * 10)
        n = pad.max() - 1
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
        valid = (np.arange(n)[None, :, None] < lengths[:, None, None] - 1) & (
            np.arange(6) % 3 < charge[:, None, None]
        )
        peaks[~valid] = 0
        maxima = peaks.max((1, 2), keepdims=True)
        peaks /= np.where(maxima == 0, 1, maxima)
        labels = np.array([f"{a}{i}+{z}" for i in range(1, n + 1) for a in "yb" for z in [1, 2, 3]])
        mz = get_fragments([mass_sequence(p) for p in peptides], [1, 2, 3], ["y", "b"])
        if mz.shape[-1] < n:
            mz = np.pad(mz, ((0, 0), (0, 0), (0, 0), (0, n - mz.shape[-1])))
        mz = mz[:, :, :, :n].transpose(0, 3, 1, 2).reshape(len(rows), -1)
        y = peaks.reshape(len(rows), -1)
        out = spectrum(ids, rows, np.broadcast_to(labels, y.shape), mz, y, valid.reshape(y.shape))
        return out.append_column(
            "fragmentation", pa.array([r["fragmentation"] for r in rows]).take(np.nonzero(valid)[0])
        )
