# Arrow and Polars expose partial type signatures.
# pyright: reportUnknownMemberType=false
"""Verify a protein-fasta digest and materialize one selection per distinct filter."""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import polars as pl
import pyarrow.parquet as pq

from . import artifacts
from .artifacts import checksum
from .config import capabilities
from .spectral import ORIGINS
from .workflow import select_precursors

if TYPE_CHECKING:
    from .config import PredictionConfig


def receipt(directory: Path) -> None:
    """Pin the producer installed when the digest was generated."""
    artifacts.write(
        directory / "producer.json",
        {"version": version("protein-fasta"), "manifest": checksum(directory / "manifest.json")},
    )


def digest(directory: Path, *, raw: bool = False) -> dict[str, Any]:
    """Check a prepared dataset and its original FASTA before reuse."""
    path = directory / "manifest.json"
    data = json.loads(path.read_text())
    producer = directory / "producer.json"
    expected_receipt = {"version": version("protein-fasta"), "manifest": checksum(path)}
    receipt = (
        expected_receipt if raw and not producer.exists() else json.loads(producer.read_text())
    )
    expected = {*ORIGINS, "precursors.parquet", "peptidoforms.parquet", "precursors.request.json"}
    if (
        receipt != expected_receipt
        or data["schema_version"] != "0.1"
        or data["mass_table"] != "monoisotopic-unimod-1"
        or data["request"] != json.loads((directory / "precursors.request.json").read_text())
        or set(data["files_sha256"]) != expected
        or not data["sources_sha256"]
        or set(data["request"]["fasta"]["paths"]) != set(data["sources_sha256"])
    ):
        msg = "incompatible protein-fasta request, producer or manifest"
        raise ValueError(msg)
    for name, digest in data["files_sha256"].items():
        if checksum(directory / name) != digest:
            msg = f"prepared digest checksum mismatch: {name}"
            raise ValueError(msg)
    for name, expected_hash in data["sources_sha256"].items():
        if checksum(Path(name)) != expected_hash:
            msg = f"FASTA does not match prepared digest: {name}"
            raise ValueError(msg)
    return data


def targets(
    root: Path, dataset: Path, cfg: PredictionConfig, request: dict[str, Any], cache: Path | None
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Share exactly the same ordered target table across compatible MS2 jobs."""
    settings = request["settings"]
    selection = artifacts.key(
        {
            "code": request["code"],
            "digest": request["digest"],
            "filters": [settings[k] for k in ("peptides", "precursors")],
            "im": bool(cfg.predictors.im),
            "methods": capabilities(cfg.predictors.enabled()["ms2"], "ms2", cfg.instrument.name)[
                "methods"
            ],
        }
    )
    directory = cache / selection if cache else root / "selection"
    path = directory / "targets.parquet"
    with artifacts.locked(directory):
        info = artifacts.verified(directory, "targets", selection)
        if info is None:
            table = pq.ParquetFile(dataset / "precursors.parquet").read()
            selected, excluded = select_precursors(table, cfg)
            # The MS2 stage takes these from its settings. Leaving them out lets
            # selections for different instruments share RT and mobility.
            frame = cast("pl.DataFrame", pl.from_arrow(selected)).drop(
                "instrument", "nce", "fragmentation", strict=False
            )
            tmp = path.with_suffix(".partial")
            frame.write_parquet(tmp)
            tmp.replace(path)
            artifacts.complete(directory, "targets", selection, excluded=excluded)
        else:
            frame = pl.read_parquet(path, glob=False)
            excluded = info["excluded"]
        artifacts.link(path, root / "targets.parquet")
    return frame, excluded
