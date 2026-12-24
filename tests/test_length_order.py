"""Exercise the real adapter policies without loading model runtimes."""

from contextlib import nullcontext

import pyarrow as pa
import pytest

from peptide_predictors import _adapter, core


@pytest.mark.parametrize(
    ("task", "model", "longest", "sort"),
    [
        ("rt", "alphapeptdeep", 12, True),
        ("im", "alphapeptdeep", 12, True),
        ("ms2", "alphapeptdeep", 12, True),
        ("ms2", "ms2pip-hcd2021", 12, True),
        ("ms2", "prosit-2026-metamorpheus", 30, False),
        ("ms2", "prosit-2026-metamorpheus", 31, True),
        ("ms2", "prosit-2026-metamorpheus", 41, True),
        ("ms2", "prosit-2025-40ptm", 30, False),
        ("rt", "deeplc", 41, False),
        ("ms2", "altimeter", 31, False),
    ],
)
def test_global_order(monkeypatch, task, model, longest, sort):
    ids = pa.array(["z", "b", "m", "a", "q"], type=pa.large_string())
    forms = ["PEPTIDEK", "M[UNIMOD:35]AAK", "AAAAAA", "M[UNIMOD:35]" + "P" * (longest - 1), "AAAA"]
    table = pa.table(
        {
            "id": ids,
            "peptidoform": forms,
            "charge": [2] * 5,
            "nce": [30] * 5,
            "precursor_mz": [450.0] * 5,
            "fragmentation": ["HCD"] * 5,
            "instrument": ["Lumos"] * 5,
        }
    )
    adapter = _adapter(task, model)
    batches = []

    def predict(infer, peptides, rows, batch_ids):
        batches.append(batch_ids.to_pylist())
        assert batch_ids.to_pylist() == [row["id"] for row in rows]
        assert peptides == [core.Peptide.parse(row["peptidoform"]) for row in rows]
        return pa.table({"id": batch_ids, "form": [r["peptidoform"] for r in rows]})

    monkeypatch.setattr(core, "verify", lambda *_: (None, {}))
    monkeypatch.setattr(adapter, "open", lambda _: nullcontext())
    monkeypatch.setattr(adapter, "predict", predict)
    result = core.run(table, adapter, None, batch_size=2)
    expected = [["b", "q"], ["m", "z"], ["a"]] if sort else [["z", "b"], ["m", "a"], ["q"]]
    assert batches == expected
    assert result["id"].equals(table["id"])
    assert result["form"].to_pylist() == forms
