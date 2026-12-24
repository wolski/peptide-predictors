"""Run the standalone JSON workflow on the complete ProteoBench HYE digest."""

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from peptide_predictors.config import preset
from peptide_predictors.workflow import select_precursors

FASTA_SHA256 = "d9ac434d88492c10c8e9a587ee7dbc9480fa0995fa07a6ba35a7da8abf39aa25"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(path):
    """Use unique canonical fully tryptic peptides with no missed cleavages."""
    if sha(path) != FASTA_SHA256:
        raise ValueError("wrong HYE FASTA checksum")
    species = Counter()
    peptides = set()
    for entry in path.read_text().split(">")[1:]:
        header, *lines = entry.splitlines()
        taxon = header.split()[0].rsplit("_", 1)[-1]
        if "Cont_" in header or taxon not in {"HUMAN", "YEAST", "ECOLI"}:
            species["excluded"] += 1
            continue
        species[taxon] += 1
        for sequence in re.split(r"(?<=[KR])(?!P)", "".join(lines).rstrip("*")):
            if 7 <= len(sequence) <= 30 and re.fullmatch("[ACDEFGHIKLMNPQRSTVWY]+", sequence):
                peptides.add(sequence)
    if not peptides or min(species[t] for t in ("HUMAN", "YEAST", "ECOLI")) < 1000:
        raise ValueError("incomplete three-species digest")
    return sorted(peptides), species


def prepare(path, shards):
    peptides, species = digest(path)
    cfg = preset("orbitrap")
    cfg.peptides.max_length = 30
    cfg.precursors.charges = [2, 3]
    cfg.runtime.batch_size = 256
    cfg.runtime.threads = 1
    checksums = {}
    count = 0
    for index in range(shards):
        shard = Path(f"part-{index:03d}")
        shard.mkdir()
        seqs = peptides[index::shards]
        forms = [seq.replace("C", "C[UNIMOD:4]") for seq in seqs]
        keys = np.arange(index, len(peptides), shards, dtype=np.int64)
        table = pa.table(
            {
                "id": np.repeat(keys * 2, 2) + np.tile([0, 1], len(keys)),
                "peptidoform": [s for s in forms for _ in range(2)],
                "charge": np.tile([2, 3], len(keys)),
            }
        )
        table, _ = select_precursors(table, cfg)
        # Retain the calculated m/z for exact reproducibility across subsequent calls.
        count += len(table)
        pq.write_table(table, shard / "input.parquet")
        (shard / "config.json").write_text(cfg.model_dump_json(indent=2))
        checksums[shard.name] = sha(shard / "input.parquet")
    return {
        "fasta_sha256": FASTA_SHA256,
        "proteins": dict(species),
        "unique_peptides": len(peptides),
        "precursor_rows": count,
        "shards": checksums,
        "config": cfg.model_dump(),
    }


def run_shard(name):
    """Each process starts cold and writes its own complete output directory."""
    path = Path(name)
    start = time.monotonic()
    with (
        TemporaryDirectory() as home,
        (path / "stdout.json").open("xb") as out,
        (path / "stderr.log").open("xb") as err,
    ):
        subprocess.run(
            ["peptide-predictors", "predict", "input.parquet", "--config", "config.json"],
            cwd=path,
            env={
                **os.environ,
                "HOME": home,
                "HOME_DIR": home,
                "KERAS_HOME": f"{home}/keras",
                "NUMBA_CACHE_DIR": f"{home}/numba",
            },
            stdout=out,
            stderr=err,
            check=True,
        )
    seconds = time.monotonic() - start
    dest = path / "results"
    report = json.loads((path / "stdout.json").read_text())
    if report != json.loads((dest / "manifest.json").read_text()):
        raise ValueError(f"manifest mismatch for {name}")
    tables = {}
    for task, info in report["outputs"].items():
        output = dest / info["file"]
        if sha(output) != info["sha256"]:
            raise ValueError(f"checksum mismatch in {output}")
        tables[task] = pq.read_table(output)
    ids = tables["rt"]["id"].to_numpy()
    peaks = tables["ms2"]
    unique, counts = np.unique(peaks["id"].to_numpy(), return_counts=True)
    if not np.array_equal(ids, unique) or not np.array_equal(ids, tables["im"]["id"].to_numpy()):
        raise ValueError(f"inconsistent IDs in {name}")
    if (
        counts.min() < 4
        or counts.max() > 12
        or len(ids) + report["excluded"]["fragments"] != report["input_rows"]
    ):
        raise ValueError(f"inconsistent counts in {name}")
    for task, column in [
        ("rt", "rt"),
        ("im", "ccs"),
        ("im", "predicted_im"),
        ("ms2", "intensity"),
        ("ms2", "mz"),
    ]:
        values = tables[task][column].to_numpy()
        if not np.isfinite(values).all() or (column != "rt" and values.min() <= 0):
            raise ValueError(f"invalid {column} in {name}")
    return {
        "seconds": seconds,
        "precursors": len(ids),
        "fragments": len(peaks),
        "id_sha256": hashlib.sha256(ids.tobytes()).hexdigest(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fasta", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--shards", type=int, default=48)
    args = parser.parse_args()
    if Path("/proc/net/route").read_text().splitlines()[1:]:
        raise RuntimeError("run with Docker --network none")
    start = time.monotonic()
    run = prepare(args.fasta, args.shards)
    run.update(
        machine=platform.machine(),
        workers=args.workers,
        image=os.environ["IMAGE_ID"],
        revision=os.environ["REVISION"],
        prepare_seconds=time.monotonic() - start,
    )
    Path("inputs.json").write_text(json.dumps(run, indent=2))
    print(
        "Prepared",
        run["proteins"],
        run["unique_peptides"],
        "peptides and",
        run["precursor_rows"],
        "precursors",
        flush=True,
    )
    start = time.monotonic()
    completed = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_shard, name): name for name in run["shards"]}
        for future in as_completed(futures):
            name = futures[future]
            try:
                completed[name] = future.result()
            except Exception:
                for pending in futures:
                    pending.cancel()
                raise
            print(f"{len(completed)}/{len(futures)} {name} {completed[name]}", flush=True)
    run.update(
        wall_seconds=time.monotonic() - start,
        results=completed,
        retained=sum(v["precursors"] for v in completed.values()),
        fragments=sum(v["fragments"] for v in completed.values()),
    )
    Path("result.json").write_text(json.dumps(run, indent=2, sort_keys=True))
    print(
        "Finished",
        run["wall_seconds"],
        "s",
        run["retained"],
        "precursors",
        run["fragments"],
        "fragments",
    )


if __name__ == "__main__":
    main()
