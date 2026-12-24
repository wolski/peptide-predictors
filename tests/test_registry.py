import hashlib
import sys
from zipfile import ZipFile

import pytest

from peptide_predictors import _adapter, registry
from peptide_predictors.cli import main


def test_registry_covers_all_adapters():
    for name, spec in registry.MODELS.items():
        for task in spec["tasks"]:
            assert _adapter(task, name).name == name
    for spec in registry.MODELS.values():
        assert spec["source"].startswith("https://") and spec["license"] and spec["version"]
        assert all(len(bytes.fromhex(x)) == 32 for x in spec["files"].values())


@pytest.fixture
def tiny(monkeypatch):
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


def test_explicit_local_install(tmp_path, monkeypatch, tiny):
    source = tmp_path / "source"
    source.mkdir()
    root = tmp_path / "cache"
    monkeypatch.setenv("PEPTIDE_MODELS", str(root))
    monkeypatch.setattr(registry, "_fetch", lambda *_: pytest.fail("unexpected network"))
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


def test_archive_allowlist(tmp_path, monkeypatch, tiny):
    def fake(url, path):
        with ZipFile(path, "w") as archive:
            archive.writestr("model.pt", b"weights")
            archive.writestr("../other", b"ignored")

    monkeypatch.setattr(registry, "_fetch", fake)
    path = registry.install("test", tmp_path)
    assert path.read_bytes() == b"weights" and list(tmp_path.iterdir()) == [path]


def test_verify_never_fetches(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "_fetch", lambda *_: pytest.fail("unexpected network"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["peptide-predictors", "models", "verify", "unispec", "--model-dir", str(tmp_path)],
    )
    with pytest.raises(SystemExit, match="2"):
        main()
    with pytest.raises(FileNotFoundError, match="CPU export"):
        registry.install("unispec", tmp_path)


def test_version_is_required(monkeypatch):
    class Wrong:
        version = "0"

    monkeypatch.setattr(registry.metadata, "distribution", lambda _: Wrong())
    with pytest.raises(ImportError, match=r"deeplc==4\.5\.1"):
        registry.verify("deeplc")
