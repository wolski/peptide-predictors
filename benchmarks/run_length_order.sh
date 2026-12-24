#!/usr/bin/env bash
set -euo pipefail
IFS=$'\n\t'

repo=$(cd "$(dirname "$0")/.." && pwd -P)
python="$repo/.venv-full/bin/python"
tool_commit=1c532218ca8152ea41f5535158cbbe2860c414ab
fork_commit=bea6263dd61ea7724e95a586f16424dea7cb0855
bench=$(mktemp -d /private/tmp/length-bench.XXXXXXXX)
export BENCH="$bench"
printf 'Benchmark directory %s\n' "$bench"
mkdir -p "$bench"/{package,fork,home,raw}
git -C "$repo" archive "$tool_commit" src | tar -xf - -C "$bench/package"
git -C "$repo/../alphapeptdeep" archive "$fork_commit" peptdeep docs/tutorials/data/timstof_speclib.tsv |
    tar -xf - -C "$bench/fork"

# Keep the original adapter for the third arm. Only the fork supports direct mixed MS2.
package="$bench/package/src/peptide_predictors"
sed -e '/# peptdeep 1.5.1 writes/,+1d' \
    -e 's/df = _data(peptides, rows)\.sort_values("nAA", kind="stable")\.reset_index(drop=True)/df = _data(peptides, rows)/' \
    -e '/^        df = df.sort_values("idx")$/d' \
    "$package/alpha.py" > "$package/alpha_unsorted.py"
grep -q '^        df = _data(peptides, rows)$' "$package/alpha_unsorted.py"

export HOME="$bench/home" KERAS_HOME="$bench/home/keras" NUMBA_CACHE_DIR="$bench/home/numba"
export PEPTIDE_MODELS="$repo/models" PYTHONPATH="$bench/package/src:$bench/fork"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2
offline=(/usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' "$python" -B)
cd "$bench"
"${offline[@]}" -m peptide_predictors.cli models verify --all > verify
groups=(
    alphapeptdeep
    'chronologer prosit-2026-metamorpheus'
    'deeplc im2deep'
    'prosit-2020-hcd prosit-2023-timstof'
    'altimeter unispec'
    ms2pip-hcd2021
)
for variant in 2024-ptm 2025-40ptm 2025-22ptm 2025-ptm1 2025-ptm2 2025-lac; do
    groups+=("prosit-$variant prosit-$variant-irt")
done
if [[ $# -gt 0 ]]; then
    groups=("$@")
fi
for group in "${groups[@]}"; do
    MODELS="$group" "${offline[@]}" "$repo/benchmarks/length_order.py"
done
"${offline[@]}" "$repo/benchmarks/summarize.py"
