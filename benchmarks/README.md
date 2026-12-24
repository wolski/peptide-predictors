# Sorting peptides by length on the Apple M4 Pro

**Sort the whole request before making AlphaPeptDeep batches.** All six pairs favored global sorting for each of RT, mobility and MS2. The median time savings were 32.4%, 27.2% and 23.7% respectively. MS²PIP also benefited on these inputs. For the remaining 21 tasks, the median change was at most 1.2% in either direction. The tool’s defaults are unchanged.

[Interactive chart](length_order.html) · [Summary CSV](summary.csv) · [All timed stages and warm-ups](trials.csv) · [Reproduction instructions](#reproduce-offline-on-macos)

**MS²PIP HCD2021** saved 7.3% in the main run and 5.8% in a [fresh-process repeat](ms2pip_repeat.csv) using the same input. Sorting won five of six pairs in each run. Median times in the repeat were 1,957.6 ms for mixed input and 1,824.3 ms for sorted input. Both runs returned identical spectra across orderings. These are repeat timings on one cohort, so a second input distribution would help establish how well the benefit generalizes.

## Why the earlier MS2 microbenchmark gave a different answer

The earlier test measured the cost of putting scores into a fragment table. Sorting one batch makes writes contiguous, but keeps the same length groups in that batch. The full test sorts the entire request before splitting it. The eight mixed batches contained 162 length groups in total. Global sorting reduced this to 31, which matters because AlphaPeptDeep calls its network once per group. The MS2 sort and restoration together cost a median 2.1 ms.

| AlphaPeptDeep MS2 strategy on the fork | Median time (ms) | Length groups |
|---|---:|---:|
| Mixed input, direct writes | 984.0 | 162 |
| Existing sort inside each batch | 973.1 | 162 |
| Sort once before splitting into batches | 751.4 | 31 |

Global sorting saved 22.9% relative to the existing within-batch workaround. All 54,756 output fragments retained their IDs, annotations and masses. The workaround produced identical intensities to mixed input. Global sorting changed some intensities by at most 1.08 × 10⁻⁶, within the combined tolerance.

## Agreement across input orders

For 14 of the 25 tasks all output values agreed exactly. A further 10 tasks passed within the specified tolerance. All 25 retained the full ID order and matching schemas. The [previous reference checks](../docs/models.md) are separate from this test of order sensitivity.

**DeepLC** had one result outside the benchmark tolerance on every pair. A separate rerun identified precursor 279, `ALTSELANARDESK`. Its uncalibrated RT was −0.32596207 in mixed order, −0.32596970 after sorting and −0.32599640 when processed alone. The mixed versus sorted difference of 0.00000763 exceeded the benchmark limit of about 0.00000426. The largest absolute difference in the entire cohort was 0.00007629 at a much larger RT of about 76.09. The separate rerun passed the [package's native DeepLC comparison](../tests/test_compomics.py) tolerance of 10⁻⁵ absolute plus 10⁻⁵ relative across all 1,024 inputs. The benchmark retains its original stricter flag.

## All model and task combinations

Times are medians in milliseconds for 1,024 precursors. Positive savings favor global length sorting. Wins count the paired trials in which sorting took less time.

| Registry ID | Task | Mixed (ms) | Sorted (ms) | Paired saving | Wins | Values |
|---|---|---:|---:|---:|---:|---|
| `alphapeptdeep` | IM | 427.8 | 312.2 | +27.17% | 6/6 | within tolerance |
| `im2deep` | IM | 5,790.7 | 5,766.4 | +0.54% | 5/6 | exact |
| `alphapeptdeep` | MS2 | 984.0 | 751.4 | +23.72% | 6/6 | within tolerance |
| `altimeter` | MS2 | 5,621.7 | 5,630.2 | <0.01% | 3/6 | exact |
| `ms2pip-hcd2021` | MS2 | 1,998.1 | 1,827.1 | +7.31% | 5/6 | exact |
| `prosit-2020-hcd` | MS2 | 3,258.1 | 3,272.5 | -1.20% | 1/6 | exact |
| `prosit-2023-timstof` | MS2 | 10,766.6 | 10,861.1 | -0.79% | 1/6 | within tolerance |
| `prosit-2024-ptm` | MS2 | 10,086.5 | 10,077.6 | +0.07% | 3/6 | within tolerance |
| `prosit-2025-22ptm` | MS2 | 9,849.7 | 9,878.7 | -0.13% | 2/6 | within tolerance |
| `prosit-2025-40ptm` | MS2 | 10,044.4 | 10,016.6 | +0.23% | 4/6 | within tolerance |
| `prosit-2025-lac` | MS2 | 2,793.2 | 2,820.6 | -0.82% | 2/6 | within tolerance |
| `prosit-2025-ptm1` | MS2 | 2,787.1 | 2,814.4 | -1.15% | 2/6 | within tolerance |
| `prosit-2025-ptm2` | MS2 | 2,820.0 | 2,820.8 | -0.23% | 3/6 | within tolerance |
| `prosit-2026-metamorpheus` | MS2 | 570.0 | 564.6 | -0.15% | 3/6 | exact |
| `unispec` | MS2 | 6,885.7 | 6,819.3 | +0.75% | 4/6 | exact |
| `alphapeptdeep` | RT | 442.5 | 298.1 | +32.41% | 6/6 | within tolerance |
| `chronologer` | RT | 886.6 | 879.6 | +0.04% | 3/6 | exact |
| `deeplc` | RT | 7,425.8 | 7,469.3 | -0.74% | 2/6 | outside tolerance |
| `prosit-2024-ptm-irt` | RT | 8,789.0 | 8,798.2 | +0.09% | 4/6 | exact |
| `prosit-2025-22ptm-irt` | RT | 8,867.8 | 8,909.4 | +0.50% | 4/6 | exact |
| `prosit-2025-40ptm-irt` | RT | 8,608.0 | 8,610.4 | -0.01% | 3/6 | exact |
| `prosit-2025-lac-irt` | RT | 1,711.9 | 1,716.4 | +0.05% | 3/6 | exact |
| `prosit-2025-ptm1-irt` | RT | 1,722.3 | 1,700.2 | +0.67% | 4/6 | exact |
| `prosit-2025-ptm2-irt` | RT | 1,716.8 | 1,727.9 | -0.61% | 1/6 | exact |
| `altimeter` | Splines | 5,695.7 | 5,698.6 | +0.25% | 3/6 | exact |

## What the comparison measures

Both arms start with the same in-memory Parquet bytes. Each timed call decodes the input, runs the public Arrow API with validation, weight verification, model loading and CPU inference, then encodes the complete result as Parquet. The sorted arm also pays for a stable sort by residue count before splitting into eight batches of 128, plus a stable restoration of the original precursor order after prediction. The timer excludes interpreter startup, the untimed warm-up, validation of the decoded result and disk access for input and output Parquet. The local weights are read on each call.

The mixed arm passes the shuffled input to each adapter. Both arms preserve any grouping internal to the underlying model. For instance, DeepLC can group sequences by length inside each incoming batch. For AlphaPeptDeep MS2, both arms use the [patched fork](https://github.com/wolski/alphapeptdeep/commit/bea6263dd61ea7724e95a586f16424dea7cb0855) and bypass the adapter's per-batch sort in a temporary copy. A third control runs the original adapter on the same fork. The installed dependencies and production adapter remain unchanged.

Each task had one warm-up per arm followed by six matched trials, three in each order. The three-arm MS2 comparison used each of the six possible orders once. Trials ran serially. Each runtime is the median of six measurements. Time saved is the median of the six values of `100 × (1 − sorted time / baseline time)`. The two medians in the time columns can therefore give a slightly different percentage. Positive values favor sorting. The interquartile range and win count describe the spread across runs on this one input sample.

## Inputs and checks

- [Public AlphaPeptDeep tutorial data](https://github.com/wolski/alphapeptdeep/blob/bea6263dd61ea7724e95a586f16424dea7cb0855/docs/tutorials/data/timstof_speclib.tsv) with SHA-256 `18bc4b70655c7ce884af61af555f0da1af3e40248e7e1b75a3b552014c23f429`
- One precursor per modified sequence and charge, restricted to 7–30 residues and charges 2–4. NumPy permutation with seed 293 selects 1,024 rows. These include 965 unique peptidoforms, 324 modified precursors and 24 different lengths. The median length is 13
- Source precursor m/z and charge, Lumos, HCD and 30% NCE for models that accept those inputs. DeepLC uses uncalibrated RT. Each model uses its registered default weights
- Input Parquet SHA-256 `2905deb85ec73622186304b56d8693604bf1938f1ed4443c7275da42c2b122a4`
- Original row ordinals as IDs. The harness checks every ID after decoding output, including the full fragment order within each precursor. It compares schemas, metadata, annotations, m/z, settings and all other non-predicted fields exactly. Predicted values are checked against `|sorted − mixed| ≤ 10⁻⁶ + 10⁻⁵ × |mixed|`
- This is a standalone software benchmark using public examples. It measures throughput and consistency across input orders. It does not establish prediction accuracy or performance for a MuMDIA study. No predicted library was saved

## Reproduce offline on macOS

The benchmark used an Apple M4 Pro on macOS 27.2.1 with native arm64 Python 3.11.14, the [tested environment](../docs/macos-arm64-py311.txt) and the local [weight registry](../src/peptide_predictors/weights.json). OpenMP, Accelerate and TensorFlow thread limits were each set to one. The macOS sandbox blocked network access and each worker checked that a loopback connection failed with EPERM.

Run the [launcher](run_length_order.sh) from the package root with the populated model pack, the full virtual environment and a sibling AlphaPeptDeep clone. It exports package commit `1c532218ca8152ea41f5535158cbbe2860c414ab` and fork commit `bea6263dd61ea7724e95a586f16424dea7cb0855` from local Git objects into a fresh temporary directory. It verifies the weights, runs the [timing harness](length_order.py) and writes the [summary and trial data](summarize.py) in the printed directory.

```sh
./benchmarks/run_length_order.sh
# Or limit the run to specific model IDs
./benchmarks/run_length_order.sh alphapeptdeep chronologer
```

In the trial data, trial 0 is the excluded warm-up. All stage times are in nanoseconds. The sorted arm's API time excludes the outer sorting and restoration steps, which are both included in total time. Each comparison in the summary uses the mixed arm as its baseline unless marked `workaround`.
