"""Exercise the real adapter policies without loading model runtimes."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pyarrow as pa
import pytest

from peptide_predictors import _adapter, core

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from peptide_predictors.core import Peptide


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
def test_global_order(
    monkeypatch: pytest.MonkeyPatch, task: str, model: str, longest: int, sort: Any
) -> None:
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
    batches: list[list[int]] = []

    def predict(
        infer: Callable[..., Any],
        peptides: list[Peptide],
        rows: list[dict[str, Any]],
        batch_ids: Any,
    ) -> pa.Table:
        batches.append(batch_ids.to_pylist())
        assert batch_ids.to_pylist() == [row["id"] for row in rows]
        assert peptides == [core.Peptide.parse(row["peptidoform"]) for row in rows]
        return pa.table({"id": batch_ids, "form": [r["peptidoform"] for r in rows]})

    monkeypatch.setattr(core, "verify", Mock(return_value=(None, {})))
    monkeypatch.setattr(adapter, "open", Mock(return_value=nullcontext()))
    monkeypatch.setattr(adapter, "predict", predict)
    result = core.run(table, adapter, None, batch_size=2)
    expected = [["b", "q"], ["m", "z"], ["a"]] if sort else [["z", "b"], ["m", "a"], ["q"]]
    assert batches == expected
    assert result["id"].equals(table["id"])
    assert result["form"].to_pylist() == forms


def test_worker_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    from io import BytesIO
    from types import SimpleNamespace

    from peptide_predictors import model_runtime as runtime

    def process(*args: Any, **kwargs: Any) -> Any:
        return nullcontext(SimpleNamespace(stdin=BytesIO(), stdout=BytesIO(), wait=lambda: 1))

    monkeypatch.setattr(runtime.subprocess, "Popen", process)
    with pytest.raises(RuntimeError, match="worker failed"), runtime.isolated("test", "path"):
        pass
    with (
        pytest.raises(RuntimeError, match="exited during"),
        runtime.isolated("test", "path") as infer,
    ):
        infer()


def test_new_tf_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    import sys
    from unittest.mock import MagicMock

    from peptide_predictors import model_runtime

    tf = MagicMock()
    pools = tf.config.threading
    pools.get_intra_op_parallelism_threads.return_value = 2
    pools.get_inter_op_parallelism_threads.return_value = 1
    monkeypatch.setenv("TF_NUM_INTRAOP_THREADS", "2")
    monkeypatch.setattr(model_runtime, "sys", MagicMock(modules={}))
    monkeypatch.setitem(sys.modules, "tensorflow", tf)
    adapter = _adapter("ms2", "prosit-2025-40ptm")
    monkeypatch.setattr(adapter, "network", Mock(return_value=nullcontext("loaded")))
    with adapter.open(tmp_path) as infer:
        assert infer == "loaded"
    pools.set_intra_op_parallelism_threads.assert_called_once_with(2)
