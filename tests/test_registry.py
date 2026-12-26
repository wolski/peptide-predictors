from __future__ import annotations

import hashlib
import sys
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock
from zipfile import ZipFile

import pytest

from peptide_predictors import _adapter, registry
from peptide_predictors.cli import main

if TYPE_CHECKING:
    from pathlib import Path


def test_registry_covers_all_adapters() -> None:
    for name, spec in registry.MODELS.items():
        for task in spec["tasks"]:
            assert _adapter(task, name).name == name
    for spec in registry.MODELS.values():
        assert spec["source"].startswith("https://")
        assert spec["license"]
        assert spec["version"]
        assert all(len(bytes.fromhex(x)) == 32 for x in spec["files"].values())


@pytest.fixture
def tiny(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    spec = {
        "tasks": ["rt"],
        "version": "1",
        "source": "https://example.org",
        "license": "test",
        "extra": "test",
        "validation": "test",
        "artifact": "small.pt",
        "files": {"small.pt": hashlib.sha256(b"weights").hexdigest()},
        "download": "https://example.org/content",
    }
    monkeypatch.setitem(registry.MODELS, "test", spec)
    return spec


def test_explicit_local_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny: dict[str, Any]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "cache"
    monkeypatch.setenv("PEPTIDE_MODELS", str(root))
    monkeypatch.setattr(registry, "_fetch", Mock(side_effect=AssertionError("unexpected network")))
    (source / "small.pt").write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        registry.install("test", source=source)
    assert not list(root.iterdir())
    (source / "small.pt").write_bytes(b"weights")
    monkeypatch.setattr(
        sys, "argv", ["peptide-predictors", "models", "download", "test", "--source", str(source)]
    )
    main()
    out = root / "small.pt"
    assert registry.install("test") == out
    out.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="SHA-256"):
        registry.install("test", source=source)
    assert out.read_bytes() == b"corrupt"


def test_archive_allowlist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny: dict[str, Any]
) -> None:
    def fake(url: str, path: Path) -> None:
        with ZipFile(path, "w") as archive:
            archive.writestr("model.pt", b"weights")
            archive.writestr("../other", b"ignored")

    monkeypatch.setattr(registry, "_fetch", fake)
    path = registry.install("test", tmp_path)
    assert path.read_bytes() == b"weights"
    assert list(tmp_path.iterdir()) == [path]


def test_verify_never_fetches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "_fetch", Mock(side_effect=AssertionError("unexpected network")))
    monkeypatch.setattr(
        sys,
        "argv",
        ["peptide-predictors", "models", "verify", "unispec", "--model-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    with pytest.raises(FileNotFoundError, match="CPU export"):
        registry.install("unispec", tmp_path)


def test_version_is_required(monkeypatch: pytest.MonkeyPatch) -> None:
    class Wrong:
        version = "0"

    monkeypatch.setattr(registry.metadata, "distribution", Mock(return_value=Wrong()))
    with pytest.raises(ImportError, match=r"deeplc==4\.5\.1"):
        registry.verify("deeplc")


@pytest.mark.parametrize("mapping", [True, False])
def test_direct_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny: dict[str, Any], mapping: Any
) -> None:
    from io import BytesIO

    url = "https://example.org/model"
    tiny["download"] = {"small.pt": url} if mapping else url
    monkeypatch.setattr(registry, "urlopen", Mock(return_value=BytesIO(b"weights")))
    assert registry.install("test", tmp_path).read_bytes() == b"weights"


def test_competing_install(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tiny: dict[str, Any]
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "small.pt").write_bytes(b"weights")
    real_copy = registry.shutil.copyfile

    def copy(src: Path, dst: Path) -> None:
        real_copy(src, dst)
        (tmp_path / "small.pt").write_bytes(b"weights")

    monkeypatch.setattr(registry.shutil, "copyfile", copy)
    assert registry.install("test", tmp_path, source) == tmp_path / "small.pt"


def test_local_package_weight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    fake = SimpleNamespace(version="2", locate_file=tmp_path.joinpath)
    monkeypatch.setattr(registry.metadata, "distribution", Mock(return_value=fake))
    assert registry.weight_root({"package": "model", "version": "2"}, None) == tmp_path / "model"


def test_reject_insecure_model_source(tmp_path: Path, tiny: dict[str, Any]) -> None:
    tiny["download"] = "file:///model"
    with pytest.raises(ValueError, match="HTTPS"):
        registry.install("test", tmp_path)
