"""Run the standalone JSON workflow on the complete ProteoBench HYE digest."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq

from peptide_predictors.config import preset

FASTA_SHA256 = "d9ac434d88492c10c8e9a587ee7dbc9480fa0995fa07a6ba35a7da8abf39aa25"


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(path, dest):
    """Run the installed producer and check the Parquet handoff before prediction."""
    subprocess.run(
        ["protein-fasta", "precursors", "--profile", "hye", "--fasta", path, "--out", dest],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    manifest = json.loads((dest / "manifest.json").read_text())
    if manifest["schema_version"] != "0.1" or manifest["request"]["profile"] != "hye":
        msg = "unexpected protein-fasta manifest"
        raise ValueError(msg)
    if list(manifest["sources_sha256"].values()) != [sha(path)]:
        msg = "wrong protein-fasta input"
        raise ValueError(msg)
    for name in ("precursors.parquet", "proteins.parquet"):
        if sha(dest / name) != manifest["files_sha256"][name]:
            msg = f"checksum mismatch for {name}"
            raise ValueError(msg)
    table = pq.read_table(
        dest / "precursors.parquet",
        columns=["id", "form_id", "peptidoform", "charge", "precursor_mz"],
    )
    if len(table) != manifest["counts"]["precursors"]:
        msg = "wrong precursor count"
        raise ValueError(msg)
    return table, manifest["counts"]


def prepare(path, shards):
    if sha(path) != FASTA_SHA256:
        msg = "wrong HYE FASTA checksum"
        raise ValueError(msg)
    if shards < 1:
        msg = "expected a positive shard count"
        raise ValueError(msg)
    dest = Path("protein-fasta")
    precursors, counts = digest(path, dest)
    if counts["unique_peptides"] != 678725 or len(precursors) != 900193:
        msg = "incomplete three-species digest"
        raise ValueError(msg)
    headers = pq.read_table(dest / "proteins.parquet", columns=["header"])["header"]
    species = Counter(header.split()[0].rsplit("_", 1)[-1] for header in headers.to_pylist())
    species["excluded"] = counts["excluded_records"]
    cfg = preset("orbitrap")
    cfg.peptides.max_length = 30
    cfg.precursors.charges = [2, 3]
    cfg.runtime.batch_size = 256
    cfg.runtime.threads = 1
    checksums = {}
    # Round-robin by sorted form, keeping both charges together and the producer IDs intact.
    assignment = precursors["form_id"].to_numpy() % shards
    inputs = precursors.drop(["form_id"])
    for index in range(shards):
        shard = Path(f"part-{index:03d}")
        shard.mkdir()
        table = inputs.take(np.flatnonzero(assignment == index))
        pq.write_table(table, shard / "input.parquet")
        (shard / "config.json").write_text(cfg.model_dump_json(indent=2))
        checksums[shard.name] = sha(shard / "input.parquet")
    return {
        "fasta_sha256": FASTA_SHA256,
        "proteins": dict(species),
        "unique_peptides": counts["unique_peptides"],
        "precursor_rows": len(precursors),
        "producer_manifest_sha256": sha(dest / "manifest.json"),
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
        msg = f"manifest mismatch for {name}"
        raise ValueError(msg)
    tables = {}
    for task, info in report["outputs"].items():
        output = dest / info["file"]
        if sha(output) != info["sha256"]:
            msg = f"checksum mismatch in {output}"
            raise ValueError(msg)
        tables[task] = pq.read_table(output)
    ids = tables["rt"]["id"].to_numpy()
    peaks = tables["ms2"]
    unique, counts = np.unique(peaks["id"].to_numpy(), return_counts=True)
    if not np.array_equal(ids, unique) or not np.array_equal(ids, tables["im"]["id"].to_numpy()):
        msg = f"inconsistent IDs in {name}"
        raise ValueError(msg)
    if (
        counts.min() < 4
        or counts.max() > 12
        or len(ids) + report["excluded"]["fragments"] != report["input_rows"]
    ):
        msg = f"inconsistent counts in {name}"
        raise ValueError(msg)
    for task, column in [
        ("rt", "rt"),
        ("im", "ccs"),
        ("im", "predicted_im"),
        ("ms2", "intensity"),
        ("ms2", "mz"),
    ]:
        values = tables[task][column].to_numpy()
        if not np.isfinite(values).all() or (column != "rt" and values.min() <= 0):
            msg = f"invalid {column} in {name}"
            raise ValueError(msg)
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
        msg = "run with Docker --network none"
        raise RuntimeError(msg)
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
