# Arrow and Polars expose partial type signatures.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import polars as pl
import pyarrow as pa
import pytest

from peptide_predictors import batching, ce

if TYPE_CHECKING:
    from collections.abc import Callable, Generator
    from pathlib import Path

    from peptide_predictors.core import Peptide


class Adapter:
    """Report the process and thread settings that evaluated each row."""

    name = "fake"
    fields = ("charge",)

    def validate(self, peptide: Peptide, row: dict[str, Any]) -> None:
        assert len(peptide.sequence) > row["charge"]

    @contextmanager
    def open(self, path: Path) -> Generator[int]:
        assert path.is_dir()
        yield 7

    def predict(
        self, infer: int, peptides: list[Peptide], rows: list[dict[str, Any]], ids: Any
    ) -> pa.Table:
        if any(r["charge"] == 5 for r in rows):
            msg = "failed batch"
            raise ArithmeticError(msg)
        return pa.table(
            {
                "id": ids,
                "value": [
                    infer * r["charge"] + len(p.sequence)
                    for p, r in zip(peptides, rows, strict=True)
                ],
                "pid": [os.getpid()] * len(rows),
                "threads": [os.environ["OMP_NUM_THREADS"]] * len(rows),
            }
        )


def _frame(charges: list[int]) -> pl.DataFrame:
    count = len(charges)
    return pl.DataFrame(
        {"id": range(count), "peptidoform": ["PEPTIDEK"] * count, "charge": charges}
    )


def test_processes_keep_order_and_values(tmp_path: Path) -> None:
    frame = _frame([i % 4 + 1 for i in range(39)])
    outputs: dict[int, pl.DataFrame] = {}
    for processes in (1, 2):
        batches = ce.batches(frame, Adapter(), 3, tmp_path, "never", 4, processes)
        outputs[processes] = cast("pl.DataFrame", pl.from_arrow(pa.concat_tables(batches)))
    assert outputs[1].select("id", "value").equals(outputs[2].select("id", "value"))
    assert outputs[2]["id"].to_list() == list(range(39))
    assert set(outputs[1]["threads"]) == {"4"}
    assert set(outputs[2]["threads"]) == {"2"}
    assert os.getpid() not in outputs[2]["pid"]


def test_process_errors_reach_the_build(tmp_path: Path) -> None:
    with pytest.raises(ArithmeticError, match="failed batch"):
        list(batching.parallel(_frame([1, 2, 5, 1]), Adapter(), 1, tmp_path, 1, 2))


def test_worker_process_holds_one_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, modules: Callable[..., Any]
) -> None:
    """Child processes are invisible to the coverage measurement, so run their steps here."""
    torch = modules("torch")
    torch.get_num_threads.return_value = 1
    monkeypatch.setattr(batching._Model, "predict", None, raising=False)
    batching._open(Adapter(), tmp_path, 3)
    torch.set_num_threads.assert_called_once_with(3)
    monkeypatch.setenv("OMP_NUM_THREADS", "3")
    batch = _frame([2]).to_arrow()
    assert batching._run(batch)["value"].to_pylist() == [22]
    batching._Model.resources.close()


@pytest.mark.models
def test_real_altimeter_is_unchanged(row: dict[str, Any]) -> None:
    from peptide_predictors import _adapter
    from peptide_predictors.registry import verify

    forms = ["AM[UNIMOD:35]PEPTIDEK", "SAMPLERK", "LLDEC[UNIMOD:4]AWWNR", "GGGGGGK"]
    frame = pl.DataFrame(
        [dict(row, id=i, peptidoform=f, charge=i + 1) for i, f in enumerate(forms)]
    )
    path, _ = verify("altimeter")
    adapter = _adapter("ms2", "altimeter")
    one, two = (
        pa.concat_tables(ce.batches(frame, adapter, 1, path, "never", threads, processes))
        for threads, processes in ((1, 1), (2, 2))
    )
    assert one.equals(two)
