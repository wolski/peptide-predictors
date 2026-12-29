"""Exercise the lossless, engine-independent packed spectrum layout."""

# pyright: reportPrivateUsage=false
from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING, Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from peptide_predictors import compact, mumdia
from peptide_predictors.artifacts import checksum
from peptide_predictors.cli import main
from peptide_predictors.compact import candidates
from peptide_predictors.config import Fragments
from peptide_predictors.library import Digestion, export, library, repack
from peptide_predictors.spectral import FILES, ORIGINS, Spectra

if TYPE_CHECKING:
    from pathlib import Path


def _input() -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    ions = pl.DataFrame(
        {
            "spectrum_id": [11, 43, 25, 1, 25],
            "role": ["target", "target", "mumdia", "mumdia", "pioneer"],
            "pair": [4, 3, 4, 3, 3],
            "precursor_mz": [450.0, 450.0, 450.0, 450.0, 450.0],
        }
    )
    peaks = candidates(
        pl.DataFrame(
            {
                "id": [11, 11, 43, 25, 1],
                "annotation": ["y5+1", "b1-H2O^2", "y1", "b3", "b2"],
                "mz": [444.99999999999994, 300.0, 311.0, 312.0, 313.0],
                "intensity": [0.0, 1.0, 0.5, 0.3, 0.7],
            }
        )
    )
    return ions, peaks, {"collision_energy": {"kind": "fixed", "nce": 28}}


def test_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ions, peaks, meta = _input()
    monkeypatch.setattr(compact, "BLOCK", 1)
    monkeypatch.setattr(compact, "RANGE", 2)
    assert compact.pack(tmp_path, ions, [peaks.head(3), peaks.tail(2)], meta) == 5
    index = pl.read_parquet(tmp_path / "spectra.parquet")
    assert index["spectrum_id"].to_list() == [43, 1, 11, 25]
    assert index["original"].to_list() == [1, 3, 0, 2]
    assert not list(tmp_path.glob("pack-*"))
    actual = pl.concat(list(compact.scan(tmp_path, meta))).select(peaks.columns)
    assert_frame_equal(
        actual.sort("spectrum_id", "source_order"),
        peaks.sort("spectrum_id", "source_order"),
        check_exact=True,
    )
    index.write_parquet(tmp_path / "spectra.parquet")
    with pytest.raises(ValueError, match="inconsistent compact"):
        list(compact.scan(tmp_path, meta))
    pl.DataFrame({"annotation": ["a1"]}).write_parquet(tmp_path / "annotations.parquet")
    with pytest.raises(ValueError, match="annotation"):
        compact.label_table(tmp_path)


def test_reject_invalid_layout(tmp_path: Path) -> None:
    ions, peaks, meta = _input()
    for frames, message in [
        ([], "no candidate"),
        ([peaks.filter(pl.col("spectrum_id") != 25)], "missing"),
        ([peaks, peaks], "repeated"),
        ([peaks.with_columns(pl.lit(9).alias("source_order"))], "source order"),
        ([peaks.with_columns(pl.lit(0, dtype=pl.Int64).alias("spectrum_id"))], "unknown"),
    ]:
        with pytest.raises(ValueError, match=message):
            compact.pack(tmp_path, ions, frames, meta)
    compact.pack(tmp_path, ions, [peaks], meta)
    path = tmp_path / "spectra.parquet"
    pl.read_parquet(path).with_columns(pl.lit(5).alias("offset")).write_parquet(path)
    with pytest.raises(ValueError, match="offsets"):
        list(compact.blocks(tmp_path, meta))


def _legacy(root: Path, source: Spectra) -> None:
    root.mkdir()
    for name in ORIGINS:
        shutil.copyfile(source.dataset / name, root / name)
    source.ions.write_parquet(root / "ions.parquet")
    peaks = pl.concat(list(source.checked())).sort(
        "spectrum_id", "source_order", descending=[True, False]
    )
    peaks.write_parquet(root / "fragments.parquet")
    meta = dict(source.meta, library_version=1, files={f: checksum(root / f) for f in FILES})
    (root / "manifest.json").write_text(json.dumps(meta))


def test_repack(tmp_path: Path, synthetic: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    raw, old, new = (tmp_path / x for x in ("raw", "old", "new"))
    library(
        fasta=[synthetic],
        digestion=Digestion(profile="hye"),
        format="parquet",
        out_lib=raw,
        ms2_model="altimeter",
        prepare_for=["mumdia"],
    )
    _legacy(old, Spectra.read(raw))
    hashes = {p: checksum(p) for p in old.iterdir()}
    with pytest.raises(ValueError, match="outside"):
        repack(lib=old, out_lib=old / "inside")
    with pytest.raises(ValueError, match="version 1"):
        repack(lib=raw, out_lib=new)
    monkeypatch.setattr(compact, "BLOCK", 1)
    assert main(["repack", "--lib", str(old), "--out-lib", str(new)]) == 0
    assert all(checksum(p) == digest for p, digest in hashes.items())
    left, right = Spectra.read(old), Spectra.read(new)
    keys = ["spectrum_id", "source_order"]
    a = pl.concat(list(left.checked())).sort(*keys)
    b = pl.concat(list(right.checked())).sort(*keys)
    assert_frame_equal(a, b.select(a.columns), check_exact=True)
    assert_frame_equal(left.ions, right.ions, check_exact=True)
    for nce in [27, 30]:
        for directory in [old, new]:
            export(
                lib=directory,
                format="mumdia",
                out_lib=tmp_path / f"{directory.name}-{nce}",
                nce=nce,
            )
        for name in ("lib_precursors.parquet", "lib_fragments.parquet"):
            assert_frame_equal(
                pl.read_parquet(tmp_path / f"old-{nce}" / name),
                pl.read_parquet(tmp_path / f"new-{nce}" / name),
                check_exact=True,
            )
    # Saving directly produces the same mass-ordered layout without a migration record.
    fresh = tmp_path / "fresh"
    Spectra.read(old).save(fresh)
    assert "repacked_from" not in Spectra.read(fresh).meta
    for directory in [old, new, fresh]:
        export(
            lib=directory, format="diann", out_lib=tmp_path / f"{directory.name}.parquet", nce=30
        )
    for name in ["new.parquet", "fresh.parquet"]:
        assert_frame_equal(
            pl.read_parquet(tmp_path / "old.parquet"),
            pl.read_parquet(tmp_path / name),
            check_exact=True,
        )
    with pytest.raises(ValueError, match="empty spectral"):
        export(lib=new, format="diann", out_lib=tmp_path / "empty.parquet", nce=30, min_fr_mz=1500)
    export(lib=new, format="mumdia", out_lib=tmp_path / "one-charge", max_pr_charge=2)
    table = right.ions.with_columns((pl.col("role") != "target").alias("decoy"))
    bad = table.with_columns((pl.col("spectrum_id") + 1000).alias("spectrum_id"))
    with pytest.raises(ValueError, match="no fragments after"):
        mumdia._spool(iter([]), tmp_path / "unused")
    with pytest.raises(ValueError, match="no candidate"):
        Spectra(tmp_path, table.head(0), [table.head(0)], {}).write_fragments(tmp_path / "empty")
    with pytest.raises(ValueError, match="incomplete spectrum"):
        mumdia.ordered(right, bad, Fragments(), 30, tmp_path, {})
    assert not mumdia.ordered(
        right, table.with_columns(-pl.col("precursor_mz")), Fragments(), 30, tmp_path, {}
    )


def test_unpaired(tmp_path: Path) -> None:
    frame = pl.DataFrame({"id": [0, 3, 4, 5, 6]})
    [(sizes, selected)] = list(mumdia._complete(iter([frame.head(1), frame.slice(1)])))
    assert sizes["position"].to_list() == [4, 5]
    assert selected["candidate_id"].to_list() == [0, 1]
    with pytest.raises(ValueError, match="no complete pairs"):
        mumdia._spool(iter([frame.head(2)]), tmp_path / "unused")
    path = tmp_path / "test.parquet"
    pl.DataFrame({"candidate_id": [0], "label": [0]}).write_parquet(path)
    labels = pl.DataFrame({"series": ["y"], "ordinal": [7], "fragment_charge": [1]})
    with pytest.raises(ValueError, match="ordinal"):
        list(mumdia._stream(path, labels, pl.Series([1]), pl.Series([7])))
