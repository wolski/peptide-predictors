"""Argument and error handling tests without models."""

import json

import pytest

from peptide_predictors.cli import main


def test_library_arguments(tmp_path, capsys):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(">sp|P1|A_HUMAN\nAAAACMDK\n")
    args = [
        "library",
        "--fasta",
        str(fasta),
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


def test_reject_incomplete_prediction_config(tmp_path):
    config = tmp_path / "rt.json"
    config.write_text('{"predictors": {"rt": {"model": "deeplc"}}}')
    with pytest.raises(SystemExit) as exc:
        main(["library", "--fasta", "example.fasta", "--config", str(config), "--dry-run"])
    assert exc.value.code == 2
