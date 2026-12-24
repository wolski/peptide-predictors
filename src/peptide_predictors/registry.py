"""The only network entry point is an explicit model installation."""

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

MODELS = json.loads(Path(__file__).with_name("weights.json").read_text(encoding="utf-8"))


def model_root(directory: str | Path | None = None) -> Path:
    return Path(directory or os.environ.get("PEPTIDE_MODELS", "models")).expanduser()


def weight_root(spec: dict[str, Any], directory: Path | str | None) -> Path:
    if name := spec.get("package"):
        try:
            dist = metadata.distribution(name)
        except metadata.PackageNotFoundError as exc:
            raise ImportError(f"install {name}=={spec['version']} for the bundled weights") from exc
        if dist.version != spec["version"]:
            raise ImportError(f"expected {name}=={spec['version']}, found {dist.version}")
        return Path(dist.locate_file(name))
    return model_root(directory)


def verify(name: str, directory: Path | str | None = None) -> tuple[Path, dict[str, str]]:
    spec = MODELS[name]
    root = weight_root(spec, directory)
    for filename, digest in spec["files"].items():
        path = root / filename
        if not path.is_file():
            raise FileNotFoundError(f"missing local model file {path}")
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"SHA-256 mismatch for {path}")
    return root / spec["artifact"], spec["files"]


def _fetch(url, destination):
    with urlopen(url, timeout=120) as response, destination.open("xb") as out:
        shutil.copyfileobj(response, out)


def _stage(spec, stage):
    """Extract only the known members. Never use the archive's own output paths."""
    url = spec["download"]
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
        raise FileNotFoundError(f"{name} requires --source with the CPU export {dest.name}")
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
