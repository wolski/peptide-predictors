"""Check atomic records and cross-device origin copies."""

from __future__ import annotations

import errno
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest

from peptide_predictors import artifacts

if TYPE_CHECKING:
    from pathlib import Path


def test_copy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src = tmp_path / "a"
    src.write_bytes(b"table")
    alias = tmp_path / "alias"
    alias.symlink_to(src)
    artifacts.link(alias, tmp_path / "copy")
    assert not (tmp_path / "copy").is_symlink()
    dst = tmp_path / "b"
    monkeypatch.setattr(
        artifacts.os, "link", Mock(side_effect=OSError(errno.EXDEV, "cross device"))
    )
    artifacts.link(src, dst)
    assert dst.read_bytes() == src.read_bytes()
    monkeypatch.setattr(artifacts.shutil, "copyfileobj", Mock())
    dst.unlink()
    src.write_bytes(b"new table")
    with pytest.raises(ValueError, match="verification"):
        artifacts.link(src, dst)
    monkeypatch.setattr(artifacts.os, "link", Mock(side_effect=FileExistsError()))
    with pytest.raises(FileExistsError):
        artifacts.link(src, dst)


def test_record(tmp_path: Path) -> None:
    file = tmp_path / "x.parquet"
    file.write_bytes(b"first")
    artifacts.complete(tmp_path, "x", "key")
    assert artifacts.verified(tmp_path, "x", "key")
    assert not artifacts.verified(tmp_path, "x", "other")
    file.write_bytes(b"new")
    assert not artifacts.verified(tmp_path, "x", "key")
