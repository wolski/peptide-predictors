"""Compare two completed HYE runs by precursor ID and fragment annotation."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from hye import sha

TASKS = {
    "rt": (["id"], ["rt"]),
    "im": (["id"], ["ccs", "predicted_im"]),
    "ms2": (["id", "annotation"], ["mz", "intensity"]),
}


def read(directory, task, keys, columns):
    info = json.loads((directory / "manifest.json").read_text())["outputs"][task]
    path = directory / info["file"]
    if sha(path) != info["sha256"]:
        msg = f"output hash mismatch for {path}"
        raise ValueError(msg)
    data = pq.read_table(path, columns=keys + columns).to_pandas()
    return data.set_index(keys, verify_integrity=True)


def compare(first, second):
    runs = [json.loads((root / "result.json").read_text()) for root in (first, second)]
    for field in ["revision", "fasta_sha256", "config", "shards", "precursor_rows"]:
        if runs[0][field] != runs[1][field]:
            msg = f"different inputs or settings for {field}"
            raise ValueError(msg)
    count = {task: Counter() for task in TASKS}
    stats = {col: Counter() for _, cols in TASKS.values() for col in cols}
    for shard in sorted(runs[0]["shards"]):
        for task, (keys, cols) in TASKS.items():
            a, b = [read(root / shard / "results", task, keys, cols) for root in (first, second)]
            common = a.index.intersection(b.index, sort=False)
            if common.empty:
                msg = f"no matching IDs in {task} for {shard}"
                raise ValueError(msg)
            count[task].update(
                matched=len(common),
                first_only=len(a) - len(common),
                second_only=len(b) - len(common),
            )
            x, y = a.loc[common], b.loc[common]
            for col in cols:
                u, v = x[col].to_numpy(dtype=float), y[col].to_numpy(dtype=float)
                delta = np.abs(u - v)
                if not np.isfinite(delta).all():
                    msg = f"nonfinite differences in {col} for {shard}"
                    raise ValueError(msg)
                metrics = stats[col]
                metrics["rows"] += len(delta)
                metrics["max_abs"] = max(metrics["max_abs"], float(delta.max()))
                metrics["sum_abs"] += float(delta.sum())
                metrics["different"] += int(np.count_nonzero(delta))
                metrics["outside_tolerance"] += int(
                    np.count_nonzero(~np.isclose(u, v, atol=1e-6, rtol=1e-5))
                )
    for metrics in stats.values():
        metrics["mean_abs"] = metrics.pop("sum_abs") / metrics["rows"]
    return {
        "machines": [run["machine"] for run in runs],
        "revision": runs[0]["revision"],
        "keys": count,
        "values": stats,
        "tolerance": "absolute difference <= 1e-6 + 1e-5 * abs(second)",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.first, args.second), indent=2))
