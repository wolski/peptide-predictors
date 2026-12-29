"""A reusable library supplies several independent precursor and energy windows."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

from peptide_predictors.artifacts import checksum
from peptide_predictors.cli import main
from peptide_predictors.config import PredictionConfig
from peptide_predictors.export_selection import Limits, select
from peptide_predictors.library import Digestion, export, library

if TYPE_CHECKING:
    from pathlib import Path
    from unittest.mock import MagicMock


def test_target_controls_boundary_and_modifications() -> None:
    cfg = PredictionConfig()
    request = {
        "peptides": {"min_length": 5, "max_length": 40},
        "precursors": {"min_mz": 200, "max_mz": None, "charges": [1, 2, 3, 4, 5]},
    }
    cfg.precursors.max_mz = 1500
    rows = pl.DataFrame(
        {
            "role": ["target", "mumdia"] * 3,
            "pair": [10, 10, 3, 3, 8, 8],
            "charge": [2, 2, 2, 2, 4, 4],
            "peptidoform": [
                "[UNIMOD:1]-AC[UNIMOD:4]DEFGK",
                "GFEDCAK",
                "AAAK",
                "AAAK",
                "PEPTIDEK",
                "EDITPEPK",
            ],
            "precursor_mz": [400.0, 399.99999999999994, 401.0, 401.0, 500.0, 500.00000000000006],
        }
    )
    limits = Limits(min_pep_len=7, max_pep_len=8, min_pr_mz=400, max_pr_mz=500)
    result, summary = select(rows, cfg, request, limits)
    assert result["pair"].to_list() == [10, 10, 8, 8]
    assert summary["excluded_targets"] == 1
    assert summary["prediction"]["max_pr_mz"] == 1500
    assert summary["observed_charges"] == [2, 4]
    assert summary["resolved"]["max_pep_len"] == 8
    with pytest.raises(ValueError, match="missing precursor charges"):
        select(rows, cfg, request, Limits(min_pr_charge=2, max_pr_charge=4))
    with pytest.raises(ValueError, match="no supported"):
        select(rows, cfg, {**request, "precursors": {"charges": [99]}}, limits)


def test_prediction_and_export_limits(
    synthetic: Path, tmp_path: Path, julia: MagicMock, capsys: pytest.CaptureFixture[str]
) -> None:
    parent = tmp_path / "broad"
    library(
        fasta=[synthetic],
        format="parquet",
        out_lib=parent,
        digestion=Digestion(profile="mumdia", min_pep_len=5, max_pep_len=40, max_pr_charge=5),
        prepare_for=["mumdia", "pioneer"],
    )
    capsys.readouterr()
    synthetic.unlink()
    hashes = {p: checksum(p) for p in parent.iterdir()}
    targets = pl.read_parquet(parent / "precursors.parquet").filter(pl.col("role") == "target")
    assert set(targets["charge"]) == {1, 2, 3, 4, 5}
    narrow = tmp_path / "narrow"
    args = ["export", "--lib", str(parent), "--format", "mumdia", "--out-lib", str(narrow)]
    main(
        [
            *args,
            "--nce",
            "30",
            "--min-pep-len",
            "7",
            "--max-pep-len",
            "30",
            "--min-pr-charge",
            "1",
            "--max-pr-charge",
            "4",
            "--min-pr-mz",
            "300",
            "--max-pr-mz",
            "1800",
            "--min-fr-mz",
            "350",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    assert report == {"out_lib": str(narrow), **json.loads((narrow / "manifest.json").read_text())}
    detail = report["export_selection"]
    assert detail["prediction"]["max_pep_len"] == 40
    assert detail["prediction"]["max_pr_charge"] == 5
    assert detail["resolved"] == detail["requested"]
    expected = targets.filter(pl.col("charge") <= 4)
    assert detail["selected_targets"] == len(expected) < len(targets)
    assert detail["excluded_targets"] == len(targets) - len(expected)
    assert report["targets"] == report["decoys"] == len(expected)
    assert report["filtered_pairs"] == report["unpairable_targets"] == 0
    ions = pl.read_parquet(narrow / "lib_precursors.parquet")
    assert ions["charge"].to_list() == [
        z for z in expected.sort("precursor_mz")["charge"] for _ in range(2)
    ]
    fragments = pl.read_parquet(narrow / "lib_fragments.parquet")
    assert fragments["cardinality"].unique().to_list() == [len(expected)]
    assert fragments["mz"].min() == 351
    assert ions["n_fragments"].unique().to_list() == [5]

    wide = tmp_path / "wide"
    export(lib=parent, format="mumdia", out_lib=wide, nce=27)
    control = json.loads((wide / "manifest.json").read_text())
    assert control["targets"] == len(targets)
    assert control["export_selection"]["requested"] == {}
    assert control["settings"]["instrument"]["nce"] == 27
    assert pl.read_parquet(wide / "lib_fragments.parquet")["cardinality"].min() == len(targets)
    diann = tmp_path / "targets.parquet"
    export(lib=parent, format="diann", out_lib=diann, min_pr_charge=2, max_pr_charge=2)
    data = pl.read_parquet(diann)
    assert data["Decoy"].sum() == 0
    assert data["Precursor.Charge"].unique().to_list() == [2]
    pioneer = tmp_path / "pairs.poin"
    export(lib=parent, format="pioneer", out_lib=pioneer, max_pr_charge=3)
    assert json.loads((pioneer / "manifest.json").read_text())["targets"] == len(
        targets.filter(pl.col("charge") <= 3)
    )
    assert {p: checksum(p) for p in parent.iterdir()} == hashes


def test_no_extrapolation(synthetic: Path, tmp_path: Path, workers: list[int]) -> None:
    src = tmp_path / "saved"
    library(
        fasta=[synthetic],
        format="parquet",
        out_lib=src,
        digestion=Digestion(profile="hye", max_pep_len=40),
        ms2_model="prosit-2020-hcd",
    )
    assert workers == [0, 1, 2, 3]
    out = tmp_path / "empty.parquet"
    cases: list[tuple[dict[str, Any], str]] = [
        ({"max_pep_len": 31}, "saved coverage"),
        ({"min_pr_charge": 1}, "saved coverage"),
        ({"max_pr_charge": 4}, "saved coverage"),
        ({"min_pr_mz": 389}, "saved coverage"),
        ({"max_pr_mz": 1011}, "saved coverage"),
        ({"min_pep_len": 14, "max_pep_len": 7}, "cannot exceed"),
        ({"min_pr_mz": float("inf")}, "finite"),
        ({"min_pep_len": 29}, "no target precursors"),
        ({"nce": 42}, "NCE|range|grid|nce"),
    ]
    for options, message in cases:
        with pytest.raises(ValueError, match=message):
            export(lib=src, format="diann", out_lib=out, **options)
        assert not out.exists()
