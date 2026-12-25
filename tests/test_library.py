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


@pytest.mark.parametrize("name", ["diann", "mumdia", "pioneer"])
def test_profile_is_independent_of_writer(name, tmp_path, capsys):
    fasta = tmp_path / "input.fasta"
    fasta.write_text(">sp|P1|ONE_HUMAN\nAAAACLDKWGDIEFPPPFGR\n")
    main(["library", "--fasta", str(fasta), "--profile", "hye", "--format", name, "--dry-run"])
    assert json.loads(capsys.readouterr().out)["counts"]["precursors"] == 3
    assert list(tmp_path.iterdir()) == [fasta]


def test_writer_validation_without_weights(tmp_path, monkeypatch, capsys):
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
    for args, msg in [
        (["--format", "pioneer", "--out-lib", "test.poin"], "PIONEER_PROJECT"),
        (["--format", "pioneer", "--out-lib", "wrong"], ".poin"),
        (["--format", "mumdia", "--out-lib", "wrong.parquet"], "directory"),
        (["--format", "mumdia", "--out-lib", str(occupied)], "already exists"),
        (["--format", "mumdia", "--config", str(incompatible), "--dry-run"], "intact b/y"),
        (["--format", "diann", "--config", str(incompatible), "--dry-run"], "only b/y"),
    ]:
        with pytest.raises(SystemExit) as exc:
            main(["library", "--fasta", "unread.fasta", *args])
        assert exc.value.code == 2
        assert msg in capsys.readouterr().err
    assert not list(occupied.iterdir())


def test_reverse_mapping_keeps_localized_sites_and_avoids_collisions():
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


def test_pair_order_and_missing_partner():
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


def test_mumdia_counts_distinct_targets_per_bin():
    import polars as pl

    from peptide_predictors.mumdia import _cardinality

    peaks = pl.DataFrame(
        {
            "candidate_id": [0, 0, 0, 1, 1, 2, 3],
            "Product.Mz": [100.001, 100.002, 199.999, 100.0, 204.0, 100.003, 200.0],
        }
    )
    assert _cardinality(peaks.lazy()).collect()["cardinality"].to_list() == [2, 2, 1, 2, 0, 2, 1]
