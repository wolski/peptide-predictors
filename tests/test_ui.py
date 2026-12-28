from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from peptide_predictors.cli import main
from peptide_predictors.config import PredictionConfig
from peptide_predictors.registry import MODELS


def test_editor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "editor.html"
    opened: list[str] = []

    def launch(uri: str) -> bool:
        opened.append(uri)
        return True

    from importlib import metadata

    monkeypatch.setattr("webbrowser.open", launch)
    monkeypatch.setattr(metadata, "distribution", Mock(side_effect=metadata.PackageNotFoundError))
    args = ["config", "ui", "--output", str(out), "--model-dir", str(tmp_path)]
    main([*args, "--no-open"])
    assert Path(capsys.readouterr().out.strip()) == out
    assert not opened
    html = out.read_text()
    assert "connect-src 'none'" in html
    assert not re.search(r"https?://|<script src|<link ", html)
    match = re.search('<script id="data" type="application/json">(.*)</script>', html)
    assert match is not None
    data = json.loads(match[1])
    assert set(data["inventory"]) == set(MODELS)
    assert not data["inventory"]["unispec"]["present"]
    assert not data["inventory"]["deeplc"]["present"]
    assert data["schema"] == PredictionConfig.model_json_schema()
    for config in data["presets"].values():
        assert PredictionConfig.model_validate(config)
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert out.read_text() == html
    main(["config", "ui"])
    path = Path(capsys.readouterr().out.strip())
    assert path.exists()
    assert opened == [path.as_uri()]
    path.unlink()


def test_browser_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr("webbrowser.open", Mock(return_value=False))
    main(["config", "ui", "--output", str(tmp_path / "offline.html")])
    assert "printed path" in capsys.readouterr().err
