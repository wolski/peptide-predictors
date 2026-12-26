"""Paired offline Parquet-to-Parquet timings on public AlphaPeptDeep tutorial inputs."""

import csv
import errno
import gc
import hashlib
import itertools
import json
import os
import socket
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

import peptide_predictors as pp
from peptide_predictors.alpha import AlphaMS2
from peptide_predictors.core import Peptide
from peptide_predictors.registry import MODELS

COUNT = 1024
BATCH = 128
SEED = 293
PAIRS = 6
ROOT = Path(os.environ["BENCH"])
FIXTURE = ROOT / "fork/docs/tutorials/data/timstof_speclib.tsv"
SHA = "18bc4b70655c7ce884af61af555f0da1af3e40248e7e1b75a3b552014c23f429"


def cohort():
    assert hashlib.sha256(FIXTURE.read_bytes()).hexdigest() == SHA
    records = {}
    with FIXTURE.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            charge = int(row["PrecursorCharge"])
            if not (7 <= len(row["PeptideSequence"]) <= 30 and 2 <= charge <= 4):
                continue
            form = row["ModifiedPeptide"].replace("(UniMod:", "[UNIMOD:").replace(")", "]")
            records[form, charge] = float(row["PrecursorMz"])
    keys = list(records)
    order = np.random.default_rng(SEED).permutation(len(keys))[:COUNT]
    rows = []
    for i, j in enumerate(order):
        form, z = keys[j]
        rows.append(
            {
                "id": i,
                "peptidoform": form,
                "charge": z,
                "precursor_mz": records[form, z],
                "nce": 30.0,
                "instrument": "Lumos",
                "fragmentation": "HCD",
            }
        )
    assert len(rows) == COUNT
    return pa.Table.from_pylist(rows)


def encode(table):
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink)
    return sink.getvalue()


def by_length(data):
    residues = pc.replace_substring_regex(data["peptidoform"], r"\[UNIMOD:[0-9]+\]", "")
    lengths = pc.binary_length(residues).to_numpy()
    return data.take(np.argsort(lengths, kind="stable"))


def measure(call, model, source, mode):
    gc.collect()
    start = perf_counter_ns()
    data = pq.ParquetFile(pa.BufferReader(source)).read()
    read = perf_counter_ns()
    if mode == "sorted":
        data = by_length(data)
    prepared = perf_counter_ns()
    output = call(data, model=model, batch_size=BATCH)
    predicted = perf_counter_ns()
    if mode == "sorted":
        # IDs are the original zero-based ordinals. Keep peak order within each ID.
        output = output.take(np.argsort(output["id"].to_numpy(), kind="stable"))
    restored = perf_counter_ns()
    result = encode(output)
    end = perf_counter_ns()
    stats = {
        "total_ns": end - start,
        "read_ns": read - start,
        "sort_ns": prepared - read,
        "api_ns": predicted - prepared,
        "restore_ns": restored - predicted,
        "write_ns": end - restored,
        "rows": len(output),
        "output_bytes": len(result),
    }
    decoded = pq.ParquetFile(pa.BufferReader(result)).read()
    ids = decoded["id"].to_numpy()
    np.testing.assert_array_equal(ids[np.r_[True, np.diff(ids) != 0]], np.arange(COUNT))
    return decoded, stats


def compare(left, right):
    assert left.schema.equals(right.schema, check_metadata=True)
    assert len(left) == len(right)
    diffs = {}
    for name in left.column_names:
        a, b = left[name], right[name]
        if a.equals(b):
            continue
        if name not in {"rt", "ccs", "predicted_im", "intensity", "coefficients", "knots"}:
            msg = f"Changed column {name}"
            raise AssertionError(msg)
        if pa.types.is_fixed_size_list(a.type):
            a, b = pc.list_flatten(a), pc.list_flatten(b)
        x, y = a.to_numpy(), b.to_numpy()
        diffs[name] = {
            "max_abs": float(np.max(np.abs(x - y))),
            "changed": int(np.count_nonzero(x != y)),
            "outside": int(np.count_nonzero(~np.isclose(y, x, rtol=1e-5, atol=1e-6))),
        }
    return diffs


def benchmark(model, task, source):
    from peptide_predictors.alpha_unsorted import AlphaMS2 as DirectMS2

    call = getattr(pp, "predict_" + task)
    modes = ["mixed", "sorted"]
    if (model, task) == ("alphapeptdeep", "ms2"):
        modes.append("workaround")
    orders = list(itertools.permutations(modes))
    dest = ROOT / "raw" / f"{model}_{task}.jsonl"
    with dest.open("x") as f:
        for trial in range(PAIRS + 1):
            order = modes if not trial else orders[(trial - 1) % len(orders)]
            tables = {}
            timings = {}
            for mode in order:
                method = AlphaMS2.predict if mode == "workaround" else DirectMS2.predict
                with patch.object(AlphaMS2, "predict", method):
                    tables[mode], timings[mode] = measure(call, model, source, mode)
            differences = {k: compare(tables["mixed"], tables[k]) for k in modes[1:]}
            row = {
                "model": model,
                "task": task,
                "trial": trial,
                "order": order,
                "times": timings,
                "differences": differences,
            }
            print(json.dumps(row), file=f, flush=True)
            print(
                model,
                task,
                trial,
                {k: round(v["total_ns"] / 1e6, 1) for k, v in timings.items()},
                differences,
                flush=True,
            )


def main():
    import peptdeep

    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", 9)) == errno.EPERM
    assert Path(peptdeep.__file__).is_relative_to(ROOT / "fork")
    assert Path(pp.__file__).is_relative_to(ROOT / "package")
    data = cohort()
    lengths = np.array([len(Peptide.parse(s).sequence) for s in data["peptidoform"].to_pylist()])
    np.testing.assert_array_equal(
        by_length(data)["id"].to_numpy(), np.argsort(lengths, kind="stable")
    )
    source = encode(data)
    print(
        "input",
        hashlib.sha256(source).hexdigest(),
        "lengths",
        np.unique(lengths, return_counts=True),
    )
    for model in os.environ.get("MODELS", " ".join(MODELS)).split():
        for task in MODELS[model]["tasks"]:
            benchmark(model, task, source)


if __name__ == "__main__":
    main()
