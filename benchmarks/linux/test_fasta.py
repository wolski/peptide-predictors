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
