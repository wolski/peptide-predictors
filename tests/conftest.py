# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
"""Lightweight stand-ins for optional model runtimes in offline unit tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock, Mock

import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from peptide_predictors import generation, pioneer
from peptide_predictors.energy import NATIVE_KNOTS

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@pytest.fixture
def modules(monkeypatch: pytest.MonkeyPatch) -> Callable[..., MagicMock]:
    """Install only the requested library imports, including intermediate packages."""

    def register(name: str, **members: object) -> MagicMock:
        module = MagicMock(name=name)
        for key, value in members.items():
            setattr(module, key, value)
        path = name.split(".")
        monkeypatch.setitem(sys.modules, name, module)
        child = module
        for end in range(len(path) - 1, 0, -1):
            prefix = ".".join(path[:end])
            parent = sys.modules.get(prefix)
            if parent is None:
                parent = MagicMock(name=prefix)
                monkeypatch.setitem(sys.modules, prefix, parent)
            monkeypatch.setattr(parent, path[end], child, raising=False)
            child = parent
        return module

    return register


@pytest.fixture
def row() -> dict[str, Any]:
    return {
        "id": 17,
        "peptidoform": "AM[UNIMOD:35]PEPTIDEK",
        "charge": 2,
        "instrument": "Lumos",
        "fragmentation": "HCD",
        "nce": 30.0,
        "precursor_mz": 560.0,
    }


@pytest.fixture
def synthetic(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Substitute inert Arrow records for all predictions. Never open models."""
    fasta = tmp_path / "synthetic.fasta"
    fasta.write_text(">sp|P1|ONE_HUMAN GN=ABCD\nAAAACLDKWGDIEFPPPFGR\n")

    def property_rows(table: pa.Table) -> pa.Table:
        return pa.Table.from_pydict(
            {
                "id": table["id"],
                "rt": [20.0] * len(table),
                "predicted_im": [0.9] * len(table),
                "ccs": [161.0] * len(table),
            }
        )

    def batches(frame: pl.DataFrame, model: Any, *args: Any) -> Iterator[pa.Table]:
        table = frame.to_arrow()
        if not hasattr(model, "info"):
            yield property_rows(table)
            return
        for key in table["id"].to_pylist():
            rows: list[dict[str, Any]] = []
            for i in range(6):
                record: dict[str, Any] = {
                    "id": key,
                    "annotation": f"y{i + 1}+1",
                    "mz": 301.0 + i * 50,
                    "intensity": 1.0 / (i + 1),
                }
                if model.info["kind"] != "fixed":
                    record.update(
                        knots=NATIVE_KNOTS.astype(np.float32).tolist(),
                        coefficients=[record["intensity"]] * 4,
                    )
                rows.append(record)
            batch = pa.Table.from_pylist(rows)
            if "knots" in batch.column_names:
                batch = batch.set_column(
                    batch.schema.get_field_index("knots"),
                    "knots",
                    batch["knots"].cast(pa.list_(pa.float32(), 8)),
                )
            yield batch

    monkeypatch.setattr(generation, "verify", Mock(return_value=(tmp_path, {})))
    from peptide_predictors import checkpoint, properties

    def launch(root: Path, path: Path, task: str, _count: int) -> Mock:
        properties.worker(root, path, task)
        return Mock(poll=Mock(return_value=0))

    monkeypatch.setattr(checkpoint, "_launch", launch)
    monkeypatch.setattr(generation, "_batches", batches)
    return fasta


@pytest.fixture
def julia(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> MagicMock:
    """Check both Arrow handoffs without requiring Julia in the Python test matrix."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "Pioneer.jl").touch()
    monkeypatch.setenv("PIONEER_PROJECT", str(tmp_path))
    monkeypatch.setattr(pioneer.shutil, "which", Mock(return_value="julia"))

    def run(cmd: list[str], **kwargs: Any) -> SimpleNamespace:
        assert kwargs["env"]["JULIA_PKG_OFFLINE"] == "true"
        action, where = cmd[-2:]
        stage = Path(where)
        if action == "shuffle":
            seqs = pl.read_ipc(stage / "sequences.arrow")["sequence"].to_list()
            orders = [[*range(1, len(seq) - 1), 0, len(seq) - 1] for seq in seqs]
            pl.DataFrame({"sequence": seqs, "order": orders}).write_ipc(stage / "orders.arrow")
        else:
            assert action == "index"
            ions = pl.read_ipc(stage / "ions.arrow")
            assert ions["is_decoy"].to_list() == [False, True] * (len(ions) // 2)
            assert ions["pair_id"].n_unique() == len(ions) // 2
            fragments = pl.read_ipc(stage / "fragments.arrow")
            assert fragments["pid"].n_unique() == len(ions)
            report = {}
            if "knots" in fragments:
                assert fragments["coefficients"][0].to_list() == [1.0] * 4
                report["sample_intensities"] = [0.98499671, 1.0, 0.99620686]
            (stage / "verified.json").write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    command = MagicMock(side_effect=run)
    monkeypatch.setattr(pioneer, "subprocess", SimpleNamespace(run=command))
    return command


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    pl.DataFrame({"form_id": [1, 1], "occurrence_id": [2, 1]}).write_parquet(
        tmp_path / "origins.parquet"
    )
    pl.DataFrame(
        {
            "occurrence_id": [2, 1],
            "protein_row": [2, 1],
            "protein_n_term": [False, True],
            "protein_c_term": [True, False],
        }
    ).write_parquet(tmp_path / "occurrences.parquet")
    pl.DataFrame(
        {"protein_row": [2, 1], "header": [">other", ">sp|P1|TEST_HUMAN GN=Alpha"]}
    ).write_parquet(tmp_path / "proteins.parquet")
    return tmp_path


@pytest.fixture
def peaks() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2],
            "Product.Mz": [300.0, 245.0],
            "Relative.Intensity": [1.0, 0.7],
            "Fragment.Type": ["y", "b"],
            "Fragment.Series.Number": [1, 1],
            "Fragment.Loss.Type": ["noloss", "noloss"],
            "Fragment.Charge": [1, 1],
            "score": [1.0, 1.0],
            "source_order": [0, 1],
        }
    )


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Execute the actual file protocol with synthetic, energy-specific scores."""
    from contextlib import nullcontext

    from peptide_predictors import ce, checkpoint

    started: list[int] = []

    def intensities(_infer: Any, _peptides: Any, rows: list[dict[str, Any]]) -> Any:
        return np.array(
            [np.linspace(0.0, float(row["nce"]) / 50, 174, dtype=np.float64) for row in rows]
        )

    def start(root: Path, path: Path, task: str, count: int) -> Mock:
        if not task.startswith("ce-"):
            from peptide_predictors import properties

            properties.worker(root, path, task)
            return Mock(poll=Mock(return_value=0))
        index = int(task[3:])
        assert count >= 1
        started.append(index)
        (root / task).mkdir(exist_ok=True)

        def poll() -> int | None:
            if not (root / "layout.json").exists():
                return None
            ce.worker(root, path, index)
            return 0

        return Mock(poll=poll)

    adapter = SimpleNamespace(open=nullcontext, intensities=intensities)
    monkeypatch.setattr(ce, "_adapter", Mock(return_value=adapter))
    monkeypatch.setattr(checkpoint, "_launch", start)
    return started
