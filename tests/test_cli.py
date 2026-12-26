# Arrow and NumPy expose partial signatures for table and array operations.
# pyright: reportUnknownMemberType=false
from __future__ import annotations

import json
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from peptide_predictors import cli, core
from peptide_predictors.config import PredictionConfig, load_config

if TYPE_CHECKING:
    from pathlib import Path


def test_predict_keeps_diagnostics_out_of_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = tmp_path / "config.json"
    settings.write_text("{}")

    def noisy_runtime(*args: Any, **kwargs: Any) -> Any:
        print("Model progress")
        return {"rows": 1}

    monkeypatch.setattr(cli, "run_config", noisy_runtime)
    cli.main(["predict", "input.parquet", "--config", str(settings)])
    output = capsys.readouterr()
    assert json.loads(output.out) == {"rows": 1}
    assert "Model progress" in output.err


def test_json_commands(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["config", "schema"]) == 0
    assert json.loads(capsys.readouterr().out) == PredictionConfig.model_json_schema()
    cli.main(["config", "init"])
    assert load_config(capsys.readouterr().out) == PredictionConfig()
    cli.main(["config", "init", "--preset", "astral"])
    cfg = tmp_path / "config.json"
    cfg.write_text(capsys.readouterr().out)
    assert json.loads(cfg.read_text())["instrument"]["name"] == "Astral"
    cli.main(["config", "validate", str(cfg)])
    assert capsys.readouterr().out == "Configuration valid\n"
    cfg.write_text('{"runtime":{"threads":2}}')
    cli.main(["config", "validate", str(cfg), "--resolved"])
    resolved = json.loads(capsys.readouterr().out)
    assert resolved["runtime"]["threads"] == 2
    assert resolved["runtime"]["offline"]
    cfg.write_text('{"runtime":{"offline": false}}')
    with pytest.raises(SystemExit, match="2"):
        cli.main(["config", "validate", str(cfg)])
    read = capsys.readouterr()
    assert not read.out
    assert "offline" in read.err


@pytest.mark.parametrize(
    "args",
    [
        ["models", "download"],
        ["models", "download", "--all", "chronologer"],
        ["models", "verify", "--source", "foo"],
        ["models", "verify", "bad-name"],
    ],
)
def test_invalid_models_arguments(args: Any) -> None:
    with pytest.raises(SystemExit, match="2"):
        cli.main(args)


@pytest.mark.parametrize(
    ("task", "args"),
    [
        ("rt", []),
        ("im", []),
        ("ms2", ["--model", "ms2pip-hcd2021"]),
        ("splines", []),
    ],
)
def test_raw_commands(
    task: str, args: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    source = tmp_path / "in.parquet"
    out = tmp_path / "out.parquet"
    pq.write_table(
        pa.table({"id": [1], "peptidoform": ["PEPTIDE"], "charge": [2], "precursor_mz": [400.7]}),
        source,
    )
    original = cli._adapter

    def fixture(*args: Any) -> Any:
        adapter = original(*args)
        adapter.open = Mock(return_value=nullcontext())

        def batch(infer: Any, peptides: Any, rows: Any, ids: Any) -> pa.Table:
            return pa.table({"id": ids})

        adapter.predict = batch
        return adapter

    monkeypatch.setattr(cli, "_adapter", fixture)
    monkeypatch.setattr(core, "verify", Mock(return_value=(None, {})))
    command = [task, str(source), str(out), "--batch-size", "2", *args]
    cli.main(command)
    assert pq.read_table(out)["id"].to_pylist() == [1]
    with pytest.raises(SystemExit, match="2"):
        cli.main(command)


def test_module_entrypoint(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import runpy
    import sys

    monkeypatch.delitem(sys.modules, "peptide_predictors.cli")
    monkeypatch.setattr(sys, "argv", ["peptide-predictors", "config", "init"])
    with pytest.raises(SystemExit, match="0"):
        runpy.run_module("peptide_predictors.cli", run_name="__main__")
    assert load_config(capsys.readouterr().out) == PredictionConfig()
