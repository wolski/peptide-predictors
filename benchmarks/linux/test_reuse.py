"""Offline library contract. Run inside the published CPU image with staged weights."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import polars as pl
import pyarrow.parquet as pq
import pytest

from peptide_predictors.artifacts import checksum
from peptide_predictors.registry import MODELS

pytestmark = pytest.mark.models


def run(*args):
    return json.loads(subprocess.check_output(["peptide-predictors", *args]))


@pytest.fixture
def fasta(tmp_path):
    path = tmp_path / "proteins.fasta"
    path.write_text(
        ">sp|P1|ONE_HUMAN test GN=ONE\nAAAACLDKWGDIEFPPPFGR\n"
        ">sp|P2|TWO_YEAST test GN=TWO\nAAAACLDK\n"
    )
    return path


def check_packed(lib, meta, kind, report):
    assert meta["library_version"] == 2
    layout = pl.read_parquet(lib / "fragments.parquet")
    assert layout.columns == ["mz", "label"]
    index = pl.read_parquet(lib / "spectra.parquet")
    assert len(index) == meta["unique_spectra"]
    signal = "intensity" if kind == "fixed" else "coefficients"
    peaks = pl.read_parquet(lib / f"{signal}.parquet")
    assert peaks.columns == [signal]
    assert all(mode == "link" for mode in meta["ms2_storage"].values())
    if kind != "fixed":
        assert len(meta["collision_energy"]["knots"]) == 8
        assert peaks.schema["coefficients"] == pl.Array(pl.Float32, 4)
    assert len(peaks) == len(layout) == index["count"].sum() == meta["fragments"]
    assert len(peaks) > report["fragments"]


@pytest.mark.parametrize(
    ("model", "kind", "calls"),
    [("altimeter", "native", 1), ("alphapeptdeep", "fitted", 4), ("ms2pip-hcd2021", "fixed", 1)],
)
def test_reuse(tmp_path, model, kind, calls, fasta, monkeypatch):
    fresh = tmp_path / "initial.speclib.parquet"
    report = run(
        "library",
        "--fasta",
        fasta,
        "--profile",
        "hye",
        "--ms2-model",
        model,
        "--format",
        "diann",
        "--nce",
        "30",
        "--prepare-for",
        "mumdia",
        "--prepare-for",
        "pioneer",
        "--out-lib",
        fresh,
    )
    lib = Path(report["library"])
    before = {p.name: checksum(p) for p in lib.iterdir()}
    meta = json.loads((lib / "manifest.json").read_text())
    assert meta["schedule"]["cores"] >= 1
    for task in ("rt", "im", "pairing", "assembly"):
        record = meta["progress"][task]
        assert record["completed"] == record["total"] > 0
    assert meta["threads"] == report["threads"]
    assert meta["threads"].keys() == meta["models"].keys()
    assert (
        meta["batch_sizes"]
        == report["batch_sizes"]
        == {task: MODELS[name]["library_batch_size"][task] for task, name in meta["models"].items()}
    )
    assert meta["ce_threads"] == report["ce_threads"]
    if kind == "fitted":
        assert len(meta["ce_threads"]) == len(meta["timings"]["ce_seconds"]) == calls
        assert sum(meta["ce_threads"]) == max(calls, meta["threads"]["ms2"])
        assert meta["reused_ce_indices"] == []
        assert not Path(str(lib) + ".work").exists()
    else:
        assert meta["ce_threads"] == []
    assert meta["collision_energy"]["kind"] == kind
    assert meta["ms2_evaluations_per_precursor"] == calls
    assert meta["targets"] == 3
    assert meta["decoys"] == 6
    assert meta["unique_spectra"] <= 9
    check_packed(lib, meta, kind, report)
    fasta.unlink()
    monkeypatch.setenv("PEPTIDE_MODELS", str(tmp_path / "unavailable"))
    for nce in (30, 27):
        dest = tmp_path / f"{nce}.parquet"
        run("export", "--lib", lib, "--format", "diann", "--nce", str(nce), "--out-lib", dest)
        assert pq.read_table(dest).equals(pq.read_table(fresh)) == (nce == 30 or kind == "fixed")
        paired = tmp_path / f"paired{nce}"
        m = run(
            "export", "--lib", lib, "--format", "mumdia", "--nce", str(nce), "--out-lib", paired
        )
        assert m["targets"] == m["decoys"] == 3
        assert m["fragment_writer"] == "ordered"
        assert pl.read_parquet(paired / "lib_fragments.parquet").height == m["fragments"]
    p = run("export", "--lib", lib, "--format", "pioneer", "--out-lib", tmp_path / "test.poin")
    assert p["pioneer"]["splines"] == (kind != "fixed")
    assert p["pioneer"]["index_widths_da"] == [5, 10]
    assert before == {p.name: checksum(p) for p in lib.iterdir()}


@pytest.mark.parametrize("fmt", ["diann", "mumdia", "pioneer"])
def test_fast(tmp_path, fasta, fmt):
    output = tmp_path / {"diann": "out.parquet", "mumdia": "out", "pioneer": "out.poin"}[fmt]
    report = run(
        "library",
        "--fasta",
        fasta,
        "--profile",
        "hye",
        "--ms2-model",
        "alphapeptdeep",
        "--nce",
        "30",
        "--format",
        fmt,
        "--fast",
        "--out-lib",
        output,
    )
    assert report["collision_energy"] == {"kind": "fixed", "nce": 30.0, "ranking": "reference"}
    assert report["ms2_evaluations_per_precursor"] == 1
    assert "library" not in report
    assert set(tmp_path.iterdir()) == {fasta, output}
    assert report["targets"] == 3


def test_save_fixed(tmp_path, fasta):
    settings = tmp_path / "fixed.json"
    settings.write_text(
        json.dumps(
            {
                "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": "alphapeptdeep"}},
                "collision_energy": {"mode": "fixed", "nce": 29},
                "runtime": {"batch_size": 1},
            }
        )
    )
    lib = tmp_path / "fixed"
    run(
        "library",
        "--format",
        "parquet",
        "--fasta",
        fasta,
        "--config",
        settings,
        "--profile",
        "hye",
        "--out-lib",
        lib,
    )
    stored = tmp_path / "stored.parquet"
    direct = tmp_path / "direct.parquet"
    run("export", "--lib", lib, "--format", "diann", "--out-lib", stored)
    run(
        "library",
        "--format",
        "diann",
        "--fasta",
        fasta,
        "--config",
        settings,
        "--profile",
        "hye",
        "--out-lib",
        direct,
        "--fast",
    )
    assert pq.read_table(stored).equals(pq.read_table(direct))
    for args, why in [
        (
            ["--format", "diann", "--nce", "27", "--out-lib", tmp_path / "wrong.parquet"],
            "fixed spectrum",
        ),
        (["--format", "mumdia", "--out-lib", tmp_path / "paired"], "missing mumdia decoys"),
    ]:
        p = subprocess.run(
            ["peptide-predictors", "export", "--lib", lib, *args],
            check=False,
            capture_output=True,
            text=True,
        )
        assert p.returncode == 2
        assert why in p.stderr
        assert not args[-1].exists()
