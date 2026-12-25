"""Offline Arrow handoff to the Pioneer fork for shuffling, indexing and reload."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pyarrow.ipc as ipc

from .config import PredictionConfig
from .library_fields import origins
from .paired import PairedWriter
from .torch_models import cubic_basis


def _arrow(file: Path, table: pl.DataFrame) -> None:
    data = table.to_arrow().combine_chunks()
    with ipc.new_file(str(file), data.schema) as writer:
        writer.write_table(data)


def _julia(action: str, stage: Path) -> None:
    project = Path(os.environ["PIONEER_PROJECT"]).expanduser().resolve()
    cmd = [
        "julia",
        "--startup-file=no",
        "--pkgimages=no",
        "-O0",
        f"--project={project}",
        str(Path(__file__).with_name("pioneer.jl")),
        action,
        str(stage.resolve()),
    ]
    result = subprocess.run(cmd, stdout=sys.stderr, env={**os.environ, "JULIA_PKG_OFFLINE": "true"})
    if result.returncode:
        raise ValueError(f"Pioneer {action} failed (Julia exit {result.returncode})")


class Pioneer(PairedWriter):
    retain_splines = True

    def configure(self, cfg: PredictionConfig) -> None:
        super().configure(cfg)
        grid = cfg.collision_energy.energies
        if (
            cfg.collision_energy.mode == "spline"
            and cfg.predictors.ms2
            and cfg.predictors.ms2.model not in {"altimeter", "ms2pip-hcd2021"}
            and (grid[0] > 21 or grid[-1] < 40)
        ):
            raise ValueError("Pioneer fitted splines must cover NCE 21 to 40")
        if (cfg.fragments.top_n or 0) > 31 or max(cfg.fragments.charges or [1]) > 3:
            raise ValueError("Pioneer requires top_n <= 31 and fragment charges <= 3")
        cfg.fragments.top_n = cfg.fragments.top_n or 31

    def validate(self, path: Path) -> None:
        if path.suffix != ".poin":
            raise ValueError("Pioneer requires a new .poin directory")
        project = os.environ.get("PIONEER_PROJECT")
        if (
            not project
            or not (Path(project).expanduser() / "src" / "Pioneer.jl").is_file()
            or not shutil.which("julia")
        ):
            raise ValueError(
                "install Julia and set PIONEER_PROJECT to the prepared Pioneer.jl fork, or use the CPU image"
            )

    def permutations(self, sequences: list[str], stage: Path) -> dict[str, list[int]]:
        if max(map(len, sequences)) > 63:
            raise ValueError("Pioneer supports fragment positions up to 63")
        _arrow(stage / "sequences.arrow", pl.DataFrame({"sequence": sequences}))
        _julia("shuffle", stage)
        orders = pl.read_ipc(stage / "orders.arrow")
        return dict(orders.iter_rows())

    def export(
        self,
        dataset: Path,
        ions: pl.DataFrame,
        peaks: pl.LazyFrame,
        target: Path,
        provenance: dict[str, Any],
    ) -> None:
        if (
            (ions["charge"] > 7).any()
            or peaks.select(pl.col("Fragment.Charge").max()).collect().item() > 3
            or (ions["n_fragments"] > 31).any()
        ):
            raise ValueError(
                "Pioneer compact encoding needs precursor charge <= 7, fragment charge <= 3 and top_n <= 31"
            )
        request = provenance["digest"]["request"]
        if request["digestion"]["specificity"] != "full":
            raise ValueError("Pioneer export requires fully specific digestion")
        stage = target.parent
        source = origins(dataset).collect()
        proteins = source.select(
            "accession",
            pl.col("entry").alias("protein_name"),
            pl.col("gene").fill_null("").alias("gene_name"),
        ).unique("accession", maintain_order=True)
        _arrow(stage / "proteins.arrow", proteins)
        # One-based starts aligned with the distinct accession list of the target.
        mapping = (
            source.unique(["form_id", "accession"], maintain_order=True)
            .group_by("form_id")
            .agg(
                (pl.col("start") + 1).cast(pl.UInt32).alias("start_idx"),
                pl.col("missed_cleavages").min().cast(pl.UInt8),
                pl.col("entry")
                .str.extract(r"_([^_;]+)$", 1)
                .fill_null("unknown")
                .unique(maintain_order=True)
                .str.join(";")
                .alias("proteome_identifiers"),
            )
        )
        variable = {rule["unimod"] for rule in request["modifications"]["variable"]}
        count = pl.sum_horizontal(
            [
                pl.col("proforma").str.count_matches(f"[UNIMOD:{uid}]", literal=True)
                for uid in variable
            ]
            or [pl.lit(0)]
        )
        optional = (
            [
                pl.col("ccs").cast(pl.Float32),
                pl.col("predicted_im").cast(pl.Float32).alias("inv_ion_mobility"),
            ]
            if "ccs" in ions
            else []
        )
        prec = ions.join(
            mapping, on="form_id", how="left", validate="m:1", maintain_order="left"
        ).select(
            "sequence",
            "structural_mods",
            "prec_charge",
            "start_idx",
            "missed_cleavages",
            "proteome_identifiers",
            pl.col("Protein.Ids").alias("accession_numbers"),
            pl.col("mz").cast(pl.Float32),
            pl.col("rt").cast(pl.Float32).alias("irt"),
            *optional,
            pl.col("decoy").alias("is_decoy"),
            (pl.col("candidate_id") // 2 + 1).cast(pl.UInt32).alias("pair_id"),
            pl.col("sequence")
            .first()
            .over("pair")
            .rank("dense")
            .cast(pl.UInt32)
            .alias("base_pep_id"),
            count.cast(pl.UInt8).alias("num_variable_modifications"),
            pl.lit(provenance["settings"]["instrument"]["nce"], dtype=pl.Float32).alias(
                "collision_energy"
            ),
        )
        _arrow(stage / "ions.arrow", prec)
        fields = []
        if "coefficients" in peaks.collect_schema():
            shared = provenance["collision_energy"]["knots"]
            fields = ["coefficients", pl.lit(shared, dtype=pl.Array(pl.Float32, 8)).alias("knots")]
        fragment_rows = peaks.select(
            (pl.col("candidate_id") + 1).cast(pl.UInt32).alias("pid"),
            pl.col("Product.Mz").cast(pl.Float32).alias("mz"),
            pl.col("Relative.Intensity").cast(pl.Float32).alias("intensity"),
            (pl.col("Fragment.Type") == "y").alias("is_y"),
            pl.col("Fragment.Series.Number").cast(pl.UInt8).alias("ordinal"),
            pl.col("Fragment.Charge").cast(pl.UInt8).alias("charge"),
            *fields,
        )
        # Julia Arrow reads the IPC file framing used by PyArrow.
        batches = iter(fragment_rows.collect_batches(chunk_size=131072))
        first = next(batches).to_arrow().combine_chunks()
        with ipc.new_file(str(stage / "fragments.arrow"), first.schema) as stream:
            stream.write_table(first)
            for frame in batches:
                stream.write_table(frame.to_arrow().combine_chunks())
        config = {
            "seed": 1844,
            "library_params": {},
            "fasta_digest_params": {"decoy_method": "shuffle"},
            "predictors": provenance["models"],
        }
        (target / "config.json").write_text(json.dumps(config))
        _julia("index", stage)
        provenance["pairing"] = "Pioneer shuffle, seed 1844, I/L collision checks"
        provenance["pioneer"] = json.loads((stage / "verified.json").read_text())
        if fields:
            # Cross-check the top peak after Julia deserialization and m/z sorting.
            energies = np.array([23.0, 30.0, 35.0])
            knots = np.array([shared] * len(energies))
            expected = cubic_basis(knots, energies) @ np.array(first["coefficients"][0].as_py())
            actual = provenance["pioneer"].pop("sample_intensities")
            if not np.allclose(actual, expected, rtol=1e-5, atol=1e-6):
                raise ValueError("Pioneer spline intensity mismatch after reload")
            provenance["pioneer"]["checked_nce"] = energies.tolist()
            provenance["normalization"] = "native model scale, cubic spline coefficients"
