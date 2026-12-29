from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
import pytest

from peptide_predictors.library import Digestion, library

if TYPE_CHECKING:
    from pathlib import Path


def test_fast_mumdia(synthetic: Path, tmp_path: Path) -> None:
    out = tmp_path / "paired"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="mumdia",
        out_lib=out,
        fast=True,
        ms2_model="unispec",
    )
    assert not (tmp_path / "paired.library").exists()
    assert pl.read_parquet(out / "lib_fragments.parquet")["cardinality"].unique().to_list() == [3]
    assert (
        pl.read_parquet(out / "lib_precursors.parquet")["protein"].to_list()
        == ["ONE_HUMAN", "DECOY_ONE_HUMAN"] * 3
    )


@pytest.mark.parametrize("fast", [True, False])
def test_failed_export_retains_only_saved_predictions(
    synthetic: Path, tmp_path: Path, fast: bool, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValueError, match="no fragments"):
        library(
            fasta=[synthetic],
            digestion=Digestion(profile="hye"),
            format="mumdia",
            out_lib=tmp_path / "paired",
            fast=fast,
            min_fr_mz=900,
        )
    assert not (tmp_path / "paired").exists()
    assert (tmp_path / "paired.library").exists() != fast
    assert ("Retry with export" in capsys.readouterr().err) != fast


def test_multiple_ranges_and_ties(
    dataset: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from peptide_predictors import mumdia

    # Two ranges, with the last pair in a partial range. Force multiple pieces
    # per range and both sides of each candidate across scan boundaries.
    monkeypatch.setattr(mumdia, "_MAX_RANGE_ROWS", 12)
    monkeypatch.setattr(mumdia, "_MAX_WRITERS", 1)
    monkeypatch.setattr(mumdia, "_INPUT_ROWS", 2)
    monkeypatch.setattr(mumdia, "_OUTPUT_ROWS", 2)
    ids = [2, 91, 7, 96, 12, 97, 20, 99]
    ions = pl.DataFrame(
        {
            "id": ids,
            "pair": [5, 5, 4, 4, 8, 8, 9, 9],
            "decoy": [False, True] * 4,
            "charge": [2] * 8,
            "sequence": ["ABCDEK", "EDCBAK"] * 4,
            "peptidoform": ["ABCDEK", "EDCBAK"] * 4,
            "precursor_mz": [400.0] * 4 + [501.0] * 4,
            "form_id": [1] * 8,
            "rt": [7.0] * 8,
        }
    )
    rows: list[dict[str, Any]] = []
    for order, score in [(2, 0.5), (1, 1.0), (0, 1.0)]:
        for i in (4, 0, 5, 1, 2, 3, 6):
            mz = (100.005, 100.0049999, 10000.0 if i % 2 else 220.0)[order]
            rows.append(
                {
                    "id": ids[i],
                    "Product.Mz": mz,
                    "Relative.Intensity": score,
                    "Fragment.Type": "y" if order else "b",
                    "Fragment.Series.Number": order + 1,
                    "Fragment.Charge": order + 1,
                    "Fragment.Loss.Type": "noloss",
                    "score": score,
                    "source_order": order,
                }
            )
    out = tmp_path / "output"
    meta: dict[str, Any] = {}
    mumdia.MuMDIA().write(dataset, ions, pl.DataFrame(rows).iter_slices(4), out, meta)
    assert meta["filtered_pairs"] == 1
    precursors = pl.read_parquet(out / "lib_precursors.parquet")
    assert "predicted_im" not in precursors
    assert precursors["n_fragments"].to_list() == [3] * 6
    path = out / "lib_fragments.parquet"
    assert pq.ParquetFile(path).schema_arrow == pa.schema(
        [
            pa.field("candidate_id", pa.uint32(), False),
            pa.field("mz", pa.float64(), False),
            pa.field("predicted_intensity", pa.float32(), False),
            pa.field("name", pa.string(), False),
            pa.field("ion_type", pa.string(), False),
            pa.field("ordinal", pa.int32(), False),
            pa.field("frag_charge", pa.int32(), False),
            pa.field("cardinality", pa.int32(), False),
        ]
    )
    # Independent Python sort, distinct target sets and Float32 rounding.
    assigned = {key: n for n, key in enumerate([7, 96, 2, 91, 12, 97])}
    kept = [r for r in rows if r["id"] in assigned]
    kept.sort(key=lambda r: (assigned[r["id"]], -r["score"], r["source_order"]))

    def bin_id(row: dict[str, Any]) -> int:
        return min(999999, round(float(np.float32(row["Product.Mz"]) * np.float32(100))))

    expected: list[tuple[Any, ...]] = []
    for row in kept:
        targets = {
            assigned[r["id"]]
            for r in kept
            if bin_id(r) == bin_id(row) and not assigned[r["id"]] % 2
        }
        series, charge, ordinal = (
            row["Fragment.Type"],
            row["Fragment.Charge"],
            row["Fragment.Series.Number"],
        )
        name = f"{series}{ordinal}" + (f"^{charge}" if charge > 1 else "")
        expected.append(
            (
                assigned[row["id"]],
                row["Product.Mz"],
                row["score"],
                name,
                series,
                ordinal,
                charge,
                len(targets),
            )
        )
    assert pl.read_parquet(path).rows() == expected
    assert not list(tmp_path.glob("ranges-*"))


def test_checks_on_range_boundaries(tmp_path: Path, peaks: pl.DataFrame) -> None:
    from peptide_predictors import mumdia

    ions = pl.DataFrame(
        {
            "id": [1, 2],
            "candidate_id": [0, 1],
            "decoy": [False, True],
            "pair": [3, 3],
            "sequence": ["ABK", "BAK"],
        }
    )
    for keys in ([None, 2], [2, 2]):
        with pytest.raises(ValueError, match="source IDs"):
            mumdia._keys(ions.with_columns(pl.Series("id", keys)))
    for invalid in (
        ions.head(1),
        ions.with_columns(candidate_id=2),
        ions.with_columns(decoy=False),
        ions.with_columns(pair=pl.Series([1, 2])),
    ):
        with pytest.raises(ValueError, match="contiguous"):
            mumdia._keys(invalid)
    with pytest.raises(ValueError, match="count does not match"):
        mumdia._partition(peaks.lazy(), mumdia._keys(ions), tmp_path, 2, 3)
    paths = [list(tmp_path.glob("*.parquet"))]
    with pytest.raises(ValueError, match="candidate IDs"):
        list(mumdia._fragments(paths, 2, pl.Series([1, 2])))
    assert not list(tmp_path.glob("*.parquet"))
    paths = mumdia._partition(peaks.lazy(), mumdia._keys(ions), tmp_path, 2, 2)
    chunks = mumdia._fragments(paths, 2, pl.Series([1, 1, 1, 1]))
    assert next(chunks).height == 2
    assert not list(tmp_path.glob("*.parquet"))
    with pytest.raises(ValueError, match="total fragment count"):
        list(chunks)


def test_partial_write_cleanup_and_retry(
    synthetic: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import Mock

    from peptide_predictors import mumdia
    from peptide_predictors.library import export
    from peptide_predictors.spectral import checksum

    parent = tmp_path / "saved"
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="parquet",
        out_lib=parent,
        prepare_for=["mumdia"],
    )
    out = tmp_path / "paired"
    before = {p: checksum(p) for p in parent.iterdir()}
    original = mumdia.pq.ParquetWriter

    def fail(path: Path, *args: Any, **kwargs: Any) -> Any:
        writer = original(path, *args, **kwargs)
        if path.parent.name.startswith("ranges-"):
            writer.write_table = Mock(side_effect=OSError("disk full"))
        return writer

    with monkeypatch.context() as patch:
        patch.setattr(mumdia.pq, "ParquetWriter", fail)
        with pytest.raises(OSError, match="disk full"):
            export(lib=parent, format="mumdia", out_lib=out)
    assert set(tmp_path.iterdir()) == {synthetic, parent}
    export(lib=parent, format="mumdia", out_lib=out)
    assert (out / "manifest.json").exists()
    assert {p: checksum(p) for p in parent.iterdir()} == before
