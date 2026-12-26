"""Collect completed paired trials, retaining warm-ups only in the raw results."""

import csv
import json
import os
from pathlib import Path

import numpy as np

from peptide_predictors.registry import MODELS

ROOT = Path(os.environ["BENCH"])


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def flatten(record):
    for i, mode in enumerate(record["order"]):
        diffs = record["differences"].get(mode, {})
        yield {
            "model": record["model"],
            "task": record["task"],
            "trial": record["trial"],
            "position": i + 1,
            "mode": mode,
            **record["times"][mode],
            "differences_from_mixed": json.dumps(diffs, separators=(",", ":")),
        }


def summarize(records, baseline):
    name, task = records[0]["model"], records[0]["task"]
    assert [r["trial"] for r in records] == list(range(7))
    pairs = records[1:]
    assert sum(r["order"].index(baseline) < r["order"].index("sorted") for r in pairs) == 3
    if baseline == "workaround":
        assert all(not r["differences"]["workaround"] for r in records)
    sizes = {arm["rows"] for r in records for arm in r["times"].values()}
    assert len(sizes) == 1

    def ms(mode, field="total_ns"):
        return np.array([r["times"][mode][field] for r in pairs]) / 1e6

    original = ms(baseline)
    ordered = ms("sorted")
    savings = 100 * (1 - ordered / original)
    errors = [d for r in pairs for d in r["differences"]["sorted"].values()]
    outside = max(sum(d["outside"] for d in r["differences"]["sorted"].values()) for r in pairs)
    status = "outside tolerance" if outside else "within tolerance" if errors else "exact"
    return {
        "model": name,
        "task": task,
        "baseline": baseline,
        "output_rows": sizes.pop(),
        "baseline_ms": round(np.median(original), 3),
        "sorted_ms": round(np.median(ordered), 3),
        "paired_saving_pct": round(np.median(savings), 3),
        "q25_pct": round(np.percentile(savings, 25), 3),
        "q75_pct": round(np.percentile(savings, 75), 3),
        "sorted_wins": int((savings > 0).sum()),
        "sort_and_restore_ms": round(
            np.median(ms("sorted", "sort_ns") + ms("sorted", "restore_ns")), 3
        ),
        "parity": status,
        "max_outside_per_trial": outside,
    }


def main():
    raw, summary = [], []
    expected = {(k, t) for k, v in MODELS.items() for t in v["tasks"]}
    seen = set()
    for path in sorted((ROOT / "raw").glob("*.jsonl")):
        records = [json.loads(s) for s in path.read_text().splitlines()]
        key = records[0]["model"], records[0]["task"]
        assert key in expected
        assert key not in seen
        assert all((r["model"], r["task"]) == key for r in records)
        seen.add(key)
        for r in records:
            raw.extend(flatten(r))
        summary.append(summarize(records, "mixed"))
        if key == ("alphapeptdeep", "ms2"):
            summary.append(summarize(records, "workaround"))
    print(f"Completed {len(seen)} of {len(expected)} registered model/task combinations")
    write_csv(ROOT / "trials.csv", raw)
    write_csv(ROOT / "summary.csv", summary)


if __name__ == "__main__":
    main()
