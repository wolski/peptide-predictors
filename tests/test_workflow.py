# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import hashlib
import json
import os
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peptide_predictors import core, parallelism, workflow
from peptide_predictors.cli import main
from peptide_predictors.config import Fragments, PredictionConfig
from peptide_predictors.workflow import predict, select_fragments, select_precursors

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from peptide_predictors.core import Peptide


def test_selection() -> None:
    cfg = PredictionConfig.model_validate(
        {
            "peptides": {"min_length": 4, "min_mass_da": 790, "max_mass_da": 810},
            "precursors": {"charges": [2, 3], "min_mz": 390, "max_mz": 405},
        }
    )
    table = pa.table(
        {
            "id": ["one", "two", "three", "four", "five"],
            "charge": [2, 3, 2, 2, 4],
            "peptidoform": ["PEPTIDE", "PEPTIDE", "[UNIMOD:1]-PEPTIDE", "AK", "PEPTIDE"],
            "nce": [31, 30, 30, 30, 30],
        }
    )
    kept, excluded = select_precursors(table, cfg)
    assert excluded == {"length": 1, "neutral_mass": 1, "charge": 1, "precursor_mz": 1}
    assert kept["id"].to_pylist() == ["one"]
    assert kept["nce"].to_pylist() == [31]
    assert kept["precursor_mz"][0].as_py() == pytest.approx(400.68725848)
    assert kept["instrument"].to_pylist() == ["Lumos"]
    boundaries = table.append_column("precursor_mz", pa.array([390.0, 405.0, 405.0, 400.0, 401.0]))
    assert len(select_precursors(boundaries, cfg)[0]) == 2
    assert workflow._mass(core.Peptide.parse("M[UNIMOD:35]PEPTIDE")) - workflow._mass(
        core.Peptide.parse("MPEPTIDE")
    ) == pytest.approx(15.994915)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"id": [None]}, "empty"),
        ({"peptidoform": ["AX"]}, "unsupported"),
        ({"peptidoform": ["M[UNIMOD:998]A"]}, "missing local mass"),
        ({"charge": [0]}, "integer"),
        ({"precursor_mz": [float("nan")]}, "positive"),
    ],
)
def test_bad_rows(change: Any, message: str) -> None:
    row = {"id": [1], "peptidoform": ["PEPTIDE"], "charge": [2]}
    with pytest.raises(ValueError, match=message):
        select_precursors(pa.table(row | change), PredictionConfig())


def test_peak_selection() -> None:
    table = pa.table(
        {
            "id": ["b"] * 7 + ["a"] * 2 + ["z"],
            "annotation": [
                "y1+1",
                "b2+1",
                "y3-H2O^2",
                "y4+2",
                "y5-NH3^2+i",
                "y6^2",
                "y2^2",
                "b2+2",
                "y3+2",
                "y2+2",
            ],
            "mz": [99.0, 100.0, 100.0, 300.0, 200.0, 150.0, 250.0, 150.0, 200.0, 200.0],
            "intensity": pa.array(
                [200.0, 150.0, 10.0, 5.0, 20.0, 2.0, 5.0, 10.0, 2.0, 0.0], pa.float32()
            ),
        }
    )
    f = Fragments(
        min_mz=100,
        max_mz=300,
        charges=[2],
        ion_types=["y"],
        neutral_losses=["H2O"],
        normalization="base_peak",
        min_relative_intensity=0.25,
        min_fragments=2,
        top_n=2,
    )
    result = select_fragments(table, f)
    assert result["annotation"].to_pylist() == ["y3-H2O^2", "y4+2"]
    assert result["intensity"].to_pylist() == [1.0, 0.5]
    assert len(select_fragments(table, Fragments(min_mz=500))) == 0
    assert select_fragments(table, Fragments()).equals(table)
    assert select_fragments(table, Fragments(ion_types=["b"])).num_rows == 2
    assert len(select_fragments(table, Fragments(neutral_losses=[]))) == 8
    assert (
        select_fragments(table, Fragments(normalization="base_peak"))["intensity"][-1].as_py() == 0
    )


@pytest.fixture
def fixed_results(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Recorded stand-ins exercise sorting, batching and file I/O without inference."""
    monkeypatch.setattr(parallelism, "_cores", lambda: 4)
    seen: list[tuple[str, list[Any]]] = []

    def fixture(task: str, name: str, reference: Any = None) -> Any:
        adapter = real(task, name, reference)

        def batch(
            infer: Callable[..., Any], peptides: list[Peptide], rows: list[dict[str, Any]], ids: Any
        ) -> pa.Table:
            assert os.environ["OMP_NUM_THREADS"] == "2"
            seen.append((task, ids.to_pylist()))
            if task == "ms2":
                if name in {"altimeter", "unispec"}:
                    assert adapter.peak_limit is None
                return pa.table(
                    {
                        "id": ids.take([i for i in range(len(ids)) for _ in range(2)]),
                        "mz": [175.0, 250.0] * len(ids),
                        "annotation": ["y2+1", "b3+1"] * len(ids),
                        "intensity": [
                            v for key in ids.to_pylist() for v in (1.0, 0.0 if key == 12 else 0.8)
                        ],
                    }
                )
            return pa.table({"id": ids, task: [0.5] * len(ids)})

        monkeypatch.setattr(adapter, "open", Mock(return_value=nullcontext()))
        monkeypatch.setattr(adapter, "predict", batch)
        return adapter

    real = workflow._adapter
    monkeypatch.setattr(workflow, "_adapter", fixture)

    def verify_fixture(name: str, directory: Path) -> tuple[Path, dict[str, str]]:
        return directory, {"fixture": "00" * 32}

    monkeypatch.setattr(workflow, "verify", verify_fixture)
    return seen


@pytest.mark.parametrize("model", ["alphapeptdeep", "unispec", "altimeter"])
def test_configured_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    fixed_results: Any,
    model: str,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    source = tmp_path / "in.parquet"
    pq.write_table(
        pa.table(
            {
                "id": pa.array([36, 12, 7], pa.uint32()),
                "peptidoform": ["PEPTIDE", "AAAA", "AAAAA"],
                "charge": [2] * 3,
            }
        ),
        source,
    )
    cfg = PredictionConfig.model_validate(
        {
            "predictors": {
                "rt": {"model": "deeplc"},
                "ms2": {"model": model},
                "im": {"model": "im2deep"},
            },
            "runtime": {"threads": 2, "sort_by_length": "always", "batch_size": 2},
            "fragments": {
                "min_relative_intensity": 0.2,
                "min_fragments": 2,
                "charges": [1],
                "normalization": "native" if model == "unispec" else "base_peak",
            },
        }
    )
    settings = tmp_path / "settings.json"
    settings.write_text(cfg.model_dump_json())
    args = ["predict", str(source), "--config", str(settings)]
    assert main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["dry_run"]
    dest = tmp_path / "results"
    assert fixed_results == []
    assert not dest.exists()
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert os.environ["OMP_NUM_THREADS"] == "4"
    assert fixed_results[:2] == [("rt", [12, 7]), ("rt", [36])]
    assert report["excluded"] == {"fragments": 1}
    assert report["threads"] == {"ms2": 2, "im": 2, "rt": 2}
    assert json.loads((dest / "manifest.json").read_text()) == report
    assert (dest / "config.json").read_text().strip() == cfg.model_dump_json(indent=2)
    assert (
        report["config_sha256"] == hashlib.sha256((dest / "config.json").read_bytes()).hexdigest()
    )
    for task in ("rt", "ms2", "im"):
        result = pq.read_table(dest / f"{task}.parquet")
        assert result["id"].type == pa.uint32()
        assert result["id"].to_pylist() == ([36, 36, 7, 7] if task == "ms2" else [36, 7])
        assert report["outputs"][task]["weights"] == {"fixture": "00" * 32}
    with pytest.raises(FileExistsError):
        predict(source, cfg)


def test_no_output_on_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_results: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.parquet"
    pq.write_table(pa.table({"id": [1], "peptidoform": ["PEPTIDE"], "charge": [2]}), source)
    cfg = PredictionConfig.model_validate({"runtime": {"threads": 2}, "fragments": {"min_mz": 500}})
    with pytest.raises(ValueError, match="no precursors passed"):
        predict(source, cfg)
    assert not (tmp_path / "results").exists()
    fixed_results.clear()
    pq.write_table(pa.table({"id": [2], "peptidoform": ["PEPTIDE"], "charge": [7]}), source)
    with pytest.raises(ValueError, match="charge"):
        predict(source, cfg)
    assert not fixed_results


def test_rt_only_calibration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fixed_results: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    source = tmp_path / "input.parquet"
    pq.write_table(
        pa.table({"id": [3, 4], "peptidoform": ["PEPTIDE", "AAAA"], "rt_minutes": [2.0, 3.0]}),
        source,
    )
    cfg = PredictionConfig.model_validate(
        {
            "runtime": {"threads": 2, "sort_by_length": "never"},
            "predictors": {"rt": {"model": "deeplc", "calibration": str(source)}},
        }
    )
    report = predict(source, cfg)
    assert report["inputs"]["calibration"]["sha256"] == report["inputs"]["precursors"]["sha256"]
    assert fixed_results == [("rt", [3, 4])]


def test_input_schema_and_empty_selection() -> None:
    cfg = PredictionConfig()
    base = pa.table({"id": [1], "peptidoform": ["PEPTIDE"], "charge": [2]})
    with pytest.raises(ValueError, match="duplicate id"):
        select_precursors(pa.concat_tables([base, base]), cfg)
    with pytest.raises(ValueError, match="duplicate input"):
        select_precursors(base.append_column("id", pa.array([1])), cfg)
    with pytest.raises(ValueError, match="missing columns"):
        select_precursors(base.drop(["id"]), cfg)
    with pytest.raises(ValueError, match="integer id"):
        select_precursors(base.set_column(0, "id", pa.array([1.0])), cfg)
    with pytest.raises(ValueError, match="unsupported fragmentation"):
        select_precursors(base.append_column("fragmentation", pa.array(["CID"])), cfg)
    cfg.peptides.min_length = 10
    with pytest.raises(ValueError, match="no precursors"):
        select_precursors(base, cfg)


def test_precursor_fragment_charge() -> None:
    table = pa.table(
        {
            "id": ["one", "two", "two"],
            "annotation": ["p", "p+2i", "p^1"],
            "mz": [200.0] * 3,
            "intensity": pa.array([2.0, 3.0, 4.0], pa.float32()),
        }
    )
    result = select_fragments(table, Fragments(charges=[2]), unispec_charges={"one": 3, "two": 2})
    assert result["annotation"].to_pylist() == ["p+2i"]
