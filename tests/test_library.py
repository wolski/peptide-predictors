"""Argument and error handling tests without models."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from peptide_predictors.cli import main

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("profile", [[], ["--profile", "default"], ["--profile", "mumdia"]])
def test_library_precursor_limits(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], profile: list[str]
) -> None:
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">sp|P1|ONE_HUMAN\nAAAACLDKWGDIEFPPPFGR\n")
    args = ["library", "--fasta", str(fasta), "--format", "diann", "--dry-run", *profile]
    main(args)
    request = json.loads(capsys.readouterr().out)["request"]
    assert request["digestion"]["missed_cleavages"] == 1
    assert request["peptides"]["min_length"] == 7
    assert request["peptides"]["max_length"] == 30
    assert request["precursors"]["charges"] == [1, 2, 3, 4]
    assert request["precursors"]["min_mz"] == 300
    assert request["precursors"]["max_mz"] == 1800
    assert request["digestion"]["enzyme"] == ("trypsin_p" if "mumdia" in profile else None)
    assert [rule["unimod"] for rule in request["modifications"]["fixed"]] == [4]

    main(
        [
            *args,
            "--missed-cleavages",
            "0",
            "--max-pep-len",
            "20",
            "--min-pr-charge",
            "2",
            "--max-pr-mz",
            "1200",
        ]
    )
    custom = json.loads(capsys.readouterr().out)["request"]
    assert custom["digestion"]["missed_cleavages"] == 0
    assert custom["peptides"]["max_length"] == 20
    assert custom["precursors"]["charges"] == [2, 3, 4]
    assert custom["precursors"]["min_mz"] == 300
    assert custom["precursors"]["max_mz"] == 1200


def test_library_arguments(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(">sp|P1|A_HUMAN\nAAAACMDK\n")
    args = [
        "library",
        "--fasta",
        str(fasta),
        "--format",
        "diann",
        "--profile",
        "hye",
        "--fixed-mod",
        "UniMod:4,57.021464,C",
        "--var-mod",
        "UniMod:35,15.994915,M",
        "--missed-cleavages",
        "1",
        "--no-met-excision",
        "--var-mods",
        "1",
        "--min-pr-charge",
        "2",
        "--max-pr-charge",
        "3",
        "--predictor",
        "--gen-spec-lib",
    ]
    main([*args, "--dry-run"])
    report = json.loads(capsys.readouterr().out)
    assert report["request"]["digestion"]["missed_cleavages"] == 1
    assert not report["request"]["digestion"]["met_excision"]
    assert report["counts"]["precursors"] == 2
    assert list(tmp_path.iterdir()) == [fasta]
    bad = tmp_path / "existing.parquet"
    bad.write_bytes(b"keep")
    for extra in (
        [],
        ["--out-lib", str(bad)],
        ["--out-lib", "unknown.speclib"],
        ["--no-predictor"],
        ["--no-gen-spec-lib"],
        ["--dry-run", "--min-fr-mz", "900", "--max-fr-mz", "100"],
        ["--dry-run", "--cut", "invalid"],
    ):
        with pytest.raises(SystemExit) as exc:
            main([*args, *extra])
        assert exc.value.code == 2
    assert bad.read_bytes() == b"keep"


def test_reject_incomplete_prediction_config(tmp_path: Path) -> None:
    config = tmp_path / "rt.json"
    config.write_text('{"predictors": {"rt": {"model": "deeplc"}}}')
    with pytest.raises(SystemExit) as exc:
        main(
            [
                "library",
                "--fasta",
                "example.fasta",
                "--format",
                "mumdia",
                "--config",
                str(config),
            ]
        )
    assert exc.value.code == 2


@pytest.mark.parametrize("name", ["diann", "mumdia", "pioneer"])
def test_profile_is_independent_of_writer(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">sp|P1|ONE_HUMAN\nAAAACLDKWGDIEFPPPFGR\n")
    main(["library", "--fasta", str(fasta), "--profile", "hye", "--format", name, "--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["counts"]["precursors"] == 3
    request = result["request"]
    assert request["digestion"]["missed_cleavages"] == 0
    assert request["precursors"]["charges"] == [2, 3]
    assert request["precursors"]["min_mz"] == 390
    assert request["precursors"]["max_mz"] == 1010
    assert list(tmp_path.iterdir()) == [fasta]


def test_writer_validation_without_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("PIONEER_PROJECT", raising=False)
    incompatible = tmp_path / "wrong.json"
    incompatible.write_text(
        json.dumps(
            {
                "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": "altimeter"}},
                "fragments": {"ion_types": ["I"]},
            }
        )
    )
    occupied = tmp_path / "library"
    occupied.mkdir()
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">one\nPEPTIDEK\n")
    for args, msg in [
        (["--format", "pioneer", "--out-lib", "test.poin"], "PIONEER_PROJECT"),
        (["--format", "pioneer", "--out-lib", "wrong"], ".poin"),
        (["--format", "mumdia", "--out-lib", "wrong.parquet"], "directory"),
        (["--format", "mumdia", "--out-lib", str(occupied)], "already exists"),
        (["--format", "mumdia", "--config", str(incompatible), "--dry-run"], "intact b/y"),
        (["--format", "diann", "--config", str(incompatible), "--dry-run"], "only b/y"),
    ]:
        with pytest.raises(SystemExit) as exc:
            main(["library", "--fasta", str(fasta), *args])
        assert exc.value.code == 2
        assert msg in capsys.readouterr().err
    assert not list(occupied.iterdir())


def test_reverse_mapping_keeps_localized_sites_and_avoids_collisions() -> None:
    from peptide_predictors.mumdia import reverse_decoys
    from peptide_predictors.paired import permute

    sequences = ["AAAACLDK", "WGDIEFPPPFGR", "PEPTIDEK", "EDLTPEPK", "AAAAK", "ICCIK", "ILILK"]
    orders = reverse_decoys(sequences)
    assert orders == reverse_decoys(sequences)
    assert set(orders) == set(sequences) - {"AAAAK", "ILILK"}
    assert (
        permute("[UNIMOD:1]-AAAAC[UNIMOD:4]LDK", orders["AAAACLDK"])
        == "[UNIMOD:1]-DLC[UNIMOD:4]AAAAK"
    )
    assert permute("WGDIEFPPPFGR", orders["WGDIEFPPPFGR"]) == "GFPPPFEIDGWR"
    decoys = {permute(seq, order).replace("I", "L") for seq, order in orders.items()}
    assert len(decoys) == len(orders)
    assert decoys.isdisjoint(seq.replace("I", "L") for seq in sequences)
    with pytest.raises(ValueError, match="permutation"):
        permute("AAC", [0, 2, 1])


def test_pair_order_and_missing_partner() -> None:
    import polars as pl

    from peptide_predictors.paired import complete_pairs

    rows = pl.DataFrame(
        {
            "id": [9, 4, 5, 8, 2, 0, 1],
            "pair": [4, 2, 2, 4, 1, 0, 0],
            "decoy": [True, False, True, False, False, False, True],
            "precursor_mz": [
                399.99999999999994,
                400.0,
                400.0,
                400.0,
                350.0,
                410.0,
                410.00000000000006,
            ],
        }
    )
    result = complete_pairs(rows)
    assert result["id"].to_list() == [4, 5, 8, 9, 0, 1]
    assert result["precursor_mz"].to_list() == [400.0] * 4 + [410.0] * 2


def test_mumdia_counts_distinct_targets_per_bin(tmp_path: Path) -> None:
    import polars as pl

    from peptide_predictors.mumdia import _bin, _cardinality

    peaks = pl.DataFrame(
        {
            "candidate_id": [0, 0, 0, 1, 1, 2, 3],
            "Product.Mz": [100.001, 100.002, 199.999, 100.0, 204.0, 100.003, 200.0],
        }
    )
    pieces = [tmp_path / "first.parquet", tmp_path / "second.parquet"]
    peaks.head(5).write_parquet(pieces[0])
    peaks.tail(2).write_parquet(pieces[1])
    counts = _cardinality([[p] for p in pieces])
    joined = peaks.with_columns(_bin()).join(counts, on="bin", how="left", maintain_order="left")
    assert joined["cardinality"].fill_null(0).to_list() == [2, 2, 1, 2, 0, 2, 1]


def test_invalid_engine_input(tmp_path: Path) -> None:
    import polars as pl

    from peptide_predictors.config import PredictionConfig
    from peptide_predictors.library import _write_engine, library
    from peptide_predictors.spectral import Spectra

    cfg = PredictionConfig()
    base = pl.DataFrame(
        {
            "id": [1],
            "role": ["target"],
            "pair": [1],
            "rt": [1.0],
            "ccs": [175.0],
            "predicted_im": [0.8],
        }
    )
    for ions, msg in [
        (base.clear(), "no complete"),
        (pl.concat([base, base]), "duplicate"),
        (base.with_columns(rt=float("inf")), "retention"),
        (base.with_columns(ccs=-2.0), "mobility"),
    ]:
        with pytest.raises(ValueError, match=msg):
            _write_engine(
                Spectra(tmp_path, ions, [], {}), "diann", tmp_path / "bad", cfg, tmp_path, None
            )
    fasta = tmp_path / "tiny.fasta"
    fasta.write_text(">tiny\nAK\n")
    config = tmp_path / "options.json"
    for settings, problem in [
        (
            {
                "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": "prosit-2020-hcd"}},
                "collision_energy": {"mode": "spline", "grid": [21, 25, 31, 39]},
            },
            "span NCE",
        ),
        (
            {
                "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": "altimeter"}},
                "fragments": {"ion_types": ["I"]},
            },
            "only b/y",
        ),
    ]:
        config.write_text(json.dumps(settings))
        with pytest.raises(ValueError, match=problem):
            library(fasta=[fasta], format="parquet", config=config, dry_run=True)
    with pytest.raises(ValueError, match="requires prediction"):
        library(fasta=[fasta], format="diann", predictor=False)
    with pytest.raises(ValueError, match="out-lib"):
        library(fasta=[fasta], format="diann")
    with pytest.raises(ValueError, match="no precursors"):
        library(fasta=[fasta], format="parquet", out_lib=tmp_path / "none")


def _models(cfg: Any) -> tuple[str, dict[str, Any]]:
    return cfg.predictors.ms2.model, cfg.fragments.model_dump()


def test_configuration_keeps_library_defaults() -> None:
    from peptide_predictors.config import PredictionConfig
    from peptide_predictors.library import _resolve

    def resolve(settings: dict[str, Any] | None) -> Any:
        cfg = None if settings is None else PredictionConfig.model_validate(settings)
        return _resolve(cfg, "mumdia", False, None, None, None, None, None)

    default = resolve(None)
    assert _models(default)[0] == "altimeter"
    assert (default.fragments.top_n, default.fragments.min_fragments) == (12, 4)
    assert _models(resolve(PredictionConfig().model_dump())) == _models(default)
    partial = resolve({"fragments": {"min_mz": 200}})
    assert partial.fragments == default.fragments.model_copy(update={"min_mz": 200})


def test_dry_run_reports_blocking_problems(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from unittest.mock import Mock

    from peptide_predictors import registry

    fasta = tmp_path / "input.fasta"
    fasta.write_text(">sp|P1|ONE_HUMAN\nAAAACLDKWGDIEFPPPFGR\n")
    args = ["library", "--fasta", str(fasta), "--format", "mumdia", "--dry-run"]
    assert main([*args, "--model-dir", str(tmp_path / "absent")]) == 2
    output = capsys.readouterr()
    problems = json.loads(output.out)["problems"]
    assert any("Altimeter.pt" in item for item in problems)
    assert all(item in output.err for item in problems)

    monkeypatch.setattr(registry, "verify", Mock())
    out = tmp_path / "paired"
    assert main([*args, "--out-lib", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["problems"] == []
    (tmp_path / "paired.library").mkdir()
    assert main([*args, "--out-lib", str(out)]) == 2
    assert json.loads(capsys.readouterr().out)["problems"] == [
        f"output already exists: {out}.library"
    ]
    assert main([*args, "--empty-fixed-mod"]) == 2
    assert "altimeter cannot predict" in capsys.readouterr().err
    with pytest.raises(SystemExit, match="2"):
        main(["library", "--fasta", "absent.fasta", "--format", "mumdia"])
    assert capsys.readouterr().err == "FASTA not found: absent.fasta\n"
