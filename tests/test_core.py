from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from peptide_predictors import predict_ms2, predict_rt, predict_splines
from peptide_predictors.torch_models import cubic_basis


def example(**changes: Any) -> pa.Table:
    values = {"id": "pep-7", "peptidoform": "AAAAAA", "charge": 3, "nce": 25, "instrument": "Lumos"}
    values.update(changes)
    return pa.Table.from_pylist([values])


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"peptidoform": "M[UNIMOD:4]AAAAA"}, "unsupported M"),
        ({"peptidoform": "AAA[+42.0]AAA"}, "unsupported peptidoform"),
        ({"peptidoform": "A[UNIMOD:999]AAAAA"}, "unsupported A"),
        ({"peptidoform": "[UNIMOD:1]-AAAAAA"}, "N-terminal"),
        ({"peptidoform": "ACDEFG"}, "expected C"),
        ({"peptidoform": "P" * 41}, "residues"),
        ({"peptidoform": "AAAXAA"}, "unsupported"),
        ({"charge": 0}, "charge"),
        ({"charge": True}, "charge"),
        ({"charge": 8}, "charge"),
        ({"nce": None}, "nce"),
        ({"nce": np.nan}, "nce"),
        ({"nce": 55}, "nce"),
    ],
)
def test_reject_before_open(tmp_path: Path, changes: Any, reason: str) -> None:
    with pytest.raises(ValueError, match=f"pep-7.*{reason}"):
        predict_ms2(example(**changes), model="altimeter", model_dir=tmp_path)


def test_aggregate_errors(tmp_path: Path) -> None:
    table = pa.concat_tables(
        [example(), example(id="bad1", charge=0), example(id="bad2", instrument="no")]
    )
    with pytest.raises(ValueError, match="bad1") as err:
        predict_ms2(table, model="unispec", model_dir=tmp_path, batch_size=1)
    assert "bad1" in str(err.value)
    assert "bad2" in str(err.value)


def test_duplicate(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate"):
        predict_rt(pa.concat_tables([example(), example()]), model_dir=tmp_path)


def test_unknown_model() -> None:
    with pytest.raises(ValueError, match="unknown model"):
        predict_splines(example(), model="unknown")


def test_invalid_batch() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        predict_rt(example(), batch_size=0)


def test_invalid_rt(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="pep-7"):
        predict_rt(example(peptidoform="Q[UNIMOD:999]AAA"), model_dir=tmp_path)


def test_missing_and_corrupt_weights(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match=r"Chronologer\.pt"):
        predict_rt(example(), model_dir=tmp_path)
    (tmp_path / "Chronologer.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="SHA-256"):
        predict_rt(example(), model_dir=tmp_path)


def test_pioneer_spans() -> None:
    path = Path(__file__).parent
    ref = np.loadtxt(path / "pioneer_basis.csv", delimiter=",")
    knots = np.load(path / "reference.npz")["alt_knots"]
    computed = cubic_basis(np.tile(knots, (len(ref), 1)), ref[:, 0])
    np.testing.assert_allclose(computed, ref[:, 1:], rtol=0, atol=1e-6)


def test_invalid_batches_and_spectra() -> None:
    from peptide_predictors import core
    from peptide_predictors.torch_models import Altimeter

    for inp in [pa.table({}), pa.table({"id": [1]}), example(id=1.2), example(id="")]:
        with pytest.raises(ValueError, match=r"empty|expected"):
            core.validate(inp, Altimeter(), 1)
    for mz, y, keep in [(1.0, 1.0, False), (0.0, 2.0, True), (100.0, -1.0, True)]:
        with pytest.raises(ValueError, match=r"fragments|invalid fragment"):
            core.spectrum(
                pa.array([1]),
                [{"nce": 30}],
                np.array([["b1"]]),
                np.array([[mz]]),
                np.array([[y]]),
                np.array([[keep]]),
            )


def test_input_table_type() -> None:
    from peptide_predictors.core import validate

    with pytest.raises(TypeError, match=r"pyarrow\.Table"):
        validate(None, None, 1)
