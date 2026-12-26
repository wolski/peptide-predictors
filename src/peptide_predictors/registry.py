"""The only network entry point is an explicit model installation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from urllib.request import urlopen
from zipfile import ZipFile

MODELS: dict[str, dict[str, Any]] = json.loads(
    Path(__file__).with_name("weights.json").read_text(encoding="utf-8")
)


def model_root(directory: str | Path | None = None) -> Path:
    """Resolve the model directory from an argument, environment or local default."""
    return Path(directory or os.environ.get("PEPTIDE_MODELS", "models")).expanduser()


def weight_root(spec: dict[str, Any], directory: Path | str | None) -> Path:
    """Locate package resources or a separately installed model pack."""
    if name := spec.get("package"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError as exc:
            msg = f"install {name}=={spec['version']} for the bundled weights"
            raise ImportError(msg) from exc
        if dist.version != spec["version"]:
            msg = f"expected {name}=={spec['version']}, found {dist.version}"
            raise ImportError(msg)
        return Path(str(dist.locate_file(name)))
    return model_root(directory)


def verify(name: str, directory: Path | str | None = None) -> tuple[Path, dict[str, str]]:
    """Check the registered hashes and return the artifact path and file digests."""
    spec = MODELS[name]
    root = weight_root(spec, directory)
    for filename, digest in spec["files"].items():
        path = root / filename
        if not path.is_file():
            msg = f"missing local model file {path}"
            raise FileNotFoundError(msg)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                msg = f"SHA-256 mismatch for {path}"
                raise ValueError(msg)
    return root / spec["artifact"], spec["files"]


def _fetch(url: str, destination: Path) -> None:
    if not url.startswith("https://"):
        msg = "expected an HTTPS model URL"
        raise ValueError(msg)
    with urlopen(url, timeout=120) as response, destination.open("xb") as out:  # noqa: S310 - HTTPS registry, verified file digests
        shutil.copyfileobj(response, out)


def _stage(spec: dict[str, Any], stage: Path) -> None:
    """Extract only the known members. Never use the archive's own output paths."""
    url: str | dict[str, str] = spec["download"]
    target = stage / spec["artifact"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(url, str) and url.endswith("/content"):
        zip_path = stage / "download.zip"
        _fetch(url, zip_path)
        with ZipFile(zip_path) as archive:
            for filename in spec["files"]:
                dest = stage / filename
                dest.parent.mkdir(parents=True, exist_ok=True)
                member = (
                    "model.pt"
                    if dest == target
                    else "model.savedmodel/" + dest.relative_to(target).as_posix()
                )
                with archive.open(member) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
    elif isinstance(url, dict):
        for filename, source in url.items():
            dest = stage / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            _fetch(source, dest)
    else:
        _fetch(url, target)


def install(
    name: str, directory: Path | str | None = None, source: Path | str | None = None
) -> Path:
    """Verify existing files or stage a verified pack, without replacing existing weights."""
    spec = MODELS[name]
    root = weight_root(spec, directory)
    dest = root / spec["artifact"]
    if "package" in spec or dest.exists():
        return verify(name, directory)[0]
    if source is None and "download" not in spec:
        msg = f"{name} requires --source with the CPU export {dest.name}"
        raise FileNotFoundError(msg)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        stage = Path(tmp)
        if source is None:
            _stage(spec, stage)
        else:
            for filename in spec["files"]:
                target = stage / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(Path(source) / filename, target)
        ready, _ = verify(name, stage)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            return verify(name, directory)[0]
        ready.rename(dest)
    return dest
