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
        "--format",
        "diann",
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
    assert report["precursors"] == 3
    assert report["fragments"] == len(lib)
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


def _native(tmp_path, dialect, settings=None):
    fasta = tmp_path / "proteins.fasta"
    fasta.write_text(
        ">sp|P1|ONE_HUMAN test GN=ONE\nAAAACLDKWGDIEFPPPFGR\n"
        ">sp|P2|TWO_YEAST test GN=TWO\nAAAACLDK\n"
    )
    directory = tmp_path / ("native.poin" if dialect == "pioneer" else "mumdia")
    cmd = [
        "peptide-predictors",
        "library",
        "--format",
        dialect,
        "--fasta",
        fasta,
        "--out-lib",
        directory,
        "--profile",
        "hye",
    ]
    if settings:
        config = tmp_path / "config.json"
        config.write_text(json.dumps(settings))
        cmd.extend(["--config", config])
    output = json.loads(subprocess.check_output(cmd, cwd=tmp_path))
    manifest = json.loads((directory / "manifest.json").read_text())
    assert output == {"out_lib": str(directory), **manifest}
    assert manifest["format"] == dialect
    assert manifest["targets"] == manifest["decoys"] == 3
    assert manifest["precursors"] == 6
    assert manifest["fragments"] > 0
    return directory, manifest


@pytest.mark.models
def test_mumdia_pairs(tmp_path):
    directory, report = _native(tmp_path, "mumdia")
    ions = pq.read_table(directory / "lib_precursors.parquet")
    peaks = pq.read_table(directory / "lib_fragments.parquet")
    assert len(peaks) == report["fragments"]
    assert ions["candidate_id"].to_pylist() == list(range(6))
    assert np.all(np.diff(ions["precursor_mz"].to_numpy()) >= 0)
    assert peaks.schema.names == [
        "candidate_id",
        "mz",
        "predicted_intensity",
        "name",
        "ion_type",
        "ordinal",
        "frag_charge",
        "cardinality",
    ]
    assert not any(field.nullable for field in peaks.schema)
    assert not any(c.null_count for c in ions.columns)
    rows = ions.to_pylist()
    bins = np.rint(peaks["mz"].to_numpy().astype(np.float32) * np.float32(100))
    ids = peaks["candidate_id"].to_numpy()
    for key, count in zip(bins, peaks["cardinality"].to_pylist(), strict=True):
        assert count == len({i for i in ids[bins == key] if rows[i]["label"] == "target"})
    assert {r["peptidoform"] for r in rows[::2]} == {"AAAAC[Carbamidomethyl]LDK", "WGDIEFPPPFGR"}
    assert {r["peptidoform"] for r in rows[1::2]} == {
        "DECOY_DLC[Carbamidomethyl]AAAAK",
        "DECOY_GFPPPFEIDGWR",
    }
    for target, decoy in zip(rows[::2], rows[1::2], strict=True):
        assert (target["label"], decoy["label"]) == ("target", "decoy")
        for key in [
            "peptidoform_id",
            "base_peptide_id",
            "charge",
            "precursor_mz",
            "predicted_irt",
            "predicted_im",
        ]:
            assert target[key] == decoy[key]
        patterns = []
        for ion in (target, decoy):
            group = [f for f in peaks.to_pylist() if f["candidate_id"] == ion["candidate_id"]]
            assert len(group) == ion["n_fragments"]
            patterns.append([p["predicted_intensity"] for p in group])
        assert patterns[0] != patterns[1]


@pytest.mark.models
@pytest.mark.parametrize(
    ("model", "mode", "kind"),
    [
        ("alphapeptdeep", "auto", "fitted"),
        ("altimeter", "auto", "native"),
        ("alphapeptdeep", "spline", "fitted"),
        ("altimeter", "fixed", "fixed"),
    ],
)
def test_pioneer_indexes(tmp_path, model, mode, kind):
    settings = {
        "collision_energy": {"mode": mode},
        "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": model}},
        "fragments": {"ion_types": ["b", "y"], "charges": [1, 2], "top_n": 12, "min_fragments": 2},
    }
    directory, report = _native(tmp_path, "pioneer", settings)
    assert report["mobility"] == "absent"
    assert report["pioneer"]["index_widths_da"] == [5, 10]
    assert report["collision_energy"]["kind"] == kind
    assert report["pioneer"]["splines"] == (kind != "fixed")
    assert (directory / "spline_knots.jls").exists() == (kind != "fixed")
    if kind != "fixed":
        assert report["pioneer"]["checked_nce"] == [23, 30, 35]
    desc = json.loads((directory / "fragment_indices.json").read_text())
    for item in desc["indexes"]:
        for name in ("main", "presearch"):
            assert (directory / item[name]).stat().st_size > 0
    from pyarrow import ipc

    ions = ipc.open_file(str(directory / "precursors_table.arrow")).read_all().to_pylist()
    assert len(ions) == 6
    for i, ion in enumerate(ions, 1):
        partner = ions[ion["partner_precursor_idx"] - 1]
        assert partner["partner_precursor_idx"] == i
        assert partner["is_decoy"] != ion["is_decoy"]
        if "C" in ion["sequence"]:
            assert ion["structural_mods"] == f"({ion['sequence'].index('C') + 1},C,Unimod:4)"
