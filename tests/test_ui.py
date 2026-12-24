import json
import re
from pathlib import Path

import pytest

from peptide_predictors.cli import main
from peptide_predictors.config import PredictionConfig
from peptide_predictors.registry import MODELS


def test_editor(tmp_path, monkeypatch, capsys):
    out = tmp_path / "editor.html"
    opened = []
    monkeypatch.setattr("webbrowser.open", lambda uri: opened.append(uri) or True)
    args = ["config", "ui", "--output", str(out), "--model-dir", str(tmp_path)]
    main([*args, "--no-open"])
    assert Path(capsys.readouterr().out.strip()) == out and not opened
    html = out.read_text()
    assert "connect-src 'none'" in html
    assert not re.search(r"https?://|<script src|<link ", html)
    data = json.loads(re.search('<script id="data" type="application/json">(.*)</script>', html)[1])
    assert set(data["inventory"]) == set(MODELS)
    assert not data["inventory"]["unispec"]["present"]
    assert data["schema"] == PredictionConfig.model_json_schema()
    for config in data["presets"].values():
        assert PredictionConfig.model_validate(config)
    with pytest.raises(SystemExit, match="2"):
        main(args)
    assert out.read_text() == html
    main(["config", "ui"])
    path = Path(capsys.readouterr().out.strip())
    assert path.exists() and opened == [path.as_uri()]
    path.unlink()


def test_browser_unavailable(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("webbrowser.open", lambda uri: False)
    main(["config", "ui", "--output", str(tmp_path / "offline.html")])
    assert "printed path" in capsys.readouterr().err
