"""Exercise the producer and the bundled predictors inside the offline CPU image."""

import json
import subprocess

import numpy as np
import pyarrow.parquet as pq
import pytest
from hye import digest, sha


@pytest.mark.models
def test_fasta_to_predictions(tmp_path):
    fasta = tmp_path / "example.fasta"
    fasta.write_text(">sp|1|A_HUMAN\nAAAACLDKWGDIEFPPPFGR\n>Cont_c_YEAST\nPPPPPPPPK\n")
    dest = tmp_path / "dataset"
    table, counts = digest(fasta, dest)
    assert counts["excluded_records"] == 1
    assert table["id"].to_pylist() == [0, 2, 3]
    assert table["charge"].to_pylist() == [2, 2, 3]
    assert table["peptidoform"][0].as_py() == "AAAAC[UNIMOD:4]LDK"
    assert table["precursor_mz"][0].as_py() == pytest.approx(410.205095777875, abs=1e-10)

    config = tmp_path / "config.json"
    config.write_text(
        json.dumps({"predictors": {"rt": {"model": "deeplc"}, "im": {"model": "im2deep"}}})
    )
    source = dest / "precursors.parquet"
    subprocess.run(
        ["peptide-predictors", "predict", source, "--config", config], cwd=tmp_path, check=True
    )
    results = tmp_path / "results"
    report = json.loads((results / "manifest.json").read_text())
    assert report["inputs"]["precursors"]["sha256"] == sha(source)
    assert report["selected_rows"] == 3
    for task, fields in (("rt", ["rt"]), ("im", ["ccs", "predicted_im"])):
        output = results / report["outputs"][task]["file"]
        assert sha(output) == report["outputs"][task]["sha256"]
        values = pq.read_table(output)
        assert values["id"].equals(table["id"])
        for field in fields:
            assert np.isfinite(values[field].to_numpy()).all()
            if field != "rt":
                assert values[field].to_numpy().min() > 0


@pytest.mark.models
def test_offline_spectral_library(tmp_path):
    """Run both CLIs and all three models with the same interpreter and no network."""
    import sys
    from importlib.metadata import version

    from peptide_predictors.diann import SCHEMA

    assert sys.version_info[:2] == (3, 12)
    assert version("cyclopts").startswith("5.")
    fasta = tmp_path / "synthetic.fasta"
    fasta.write_text(
        ">sp|P1|ONE_HUMAN test GN=ONE\nAAAACLDKWGDIEFPPPFGR\n"
        ">sp|P2|TWO_YEAST test GN=TWO\nAAAACLDK\n"
    )
    out = tmp_path / "synthetic.speclib.parquet"
    cmd = [
        "peptide-predictors",
        "library",
        "--fasta",
        fasta,
        "--out-lib",
        out,
        "--predictor",
        "--gen-spec-lib",
        "--cut",
        "K*,R*,!*P",
        "--missed-cleavages",
        "0",
        "--min-pep-len",
        "7",
        "--max-pep-len",
        "30",
        "--fixed-mod",
        "UniMod:4,57.021464,C",
        "--min-pr-charge",
        "2",
        "--max-pr-charge",
        "3",
        "--min-pr-mz",
        "390",
        "--max-pr-mz",
        "1010",
    ]
    report = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    lib = pq.read_table(out)
    assert lib.schema.equals(SCHEMA)
    assert json.loads(lib.schema.metadata[b"peptide-predictors"])["models"] == report["models"]
    assert report["precursors"] == 3 and report["fragments"] == len(lib)
    assert set(lib["Precursor.Id"].to_pylist()) == {
        "AAAAC(UniMod:4)LDK2",
        "WGDIEFPPPFGR2",
        "WGDIEFPPPFGR3",
    }
    for key in lib["Precursor.Id"].unique().to_pylist():
        group = [r for r in lib.to_pylist() if r["Precursor.Id"] == key]
        assert 4 <= len(group) <= 12
        assert [row["Flags"] for row in group] == [17] + [1] * (len(group) - 1)
        assert all(row["Source.Id"] == "" and row["Decoy"] == 0 for row in group)
        assert max(r["Relative.Intensity"] for r in group) == 1
        assert all(
            r["Fragment.Type"] in ("b", "y") and r["IM"] > 0 and np.isfinite(r["RT"]) for r in group
        )
        if key.startswith("AAA"):
            assert all(
                r["Protein.Ids"] == "P1;P2" and r["Genes"] == "ONE;TWO" and r["Proteotypic"] == 0
                for r in group
            )
        else:
            assert all(r["Protein.Ids"] == "P1" and r["Proteotypic"] == 1 for r in group)
