# Sampling collision energies for FASTA libraries

**All fitted models sample four collision energies by default.** The FASTA CLI, configured predictions and Python spline API use the same model-specific points. An explicit grid is required to use eight energies. Both choices store four nonnegative cubic coefficients per fragment.

The [registry](https://github.com/wolski/peptide-predictors/blob/main/src/peptide_predictors/weights.json) stores the default, the selected four-point candidate and its validation status next to each versioned model. `library --dry-run` shows the effective grid, and the saved manifest records it.

| Fitted model ID | Default grid | Default samples | Precursors | Median 4 | Median 8 | P05 4 | P05 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| `unispec` | 20, 26, 32, 41 | 4 | 2304 | 0.9276 | 0.9384 | 0.7581 | 0.8015 |
| `prosit-2020-hcd` | 20, 28, 34, 41 | 4 | 2304 | 0.9801 | 0.9854 | 0.9393 | 0.9541 |
| `prosit-2023-timstof` | 20, 28, 34, 41 | 4 | 2304 | 0.9893 | 0.9923 | 0.9668 | 0.9758 |
| `prosit-2024-ptm` | 20, 28, 34, 41 | 4 | 2432 | 0.9798 | 0.9856 | 0.9365 | 0.9545 |
| `prosit-2025-40ptm` | 20, 28, 34, 41 | 4 | 2432 | 0.9767 | 0.9834 | 0.9236 | 0.9476 |
| `prosit-2025-22ptm` | 20, 28, 34, 41 | 4 | 2432 | 0.9791 | 0.9853 | 0.9343 | 0.9521 |
| `prosit-2025-ptm1` | 20, 28, 34, 41 | 4 | 2432 | 0.9809 | 0.9863 | 0.9390 | 0.9551 |
| `prosit-2025-ptm2` | 20, 26, 34, 41 | 4 | 2304 | 0.9831 | 0.9882 | 0.9541 | 0.9680 |
| `prosit-2025-lac` | 20, 28, 34, 41 | 4 | 2432 | 0.9809 | 0.9863 | 0.9390 | 0.9551 |
| `alphapeptdeep` | 20, 26, 32, 41 | 4 | 2432 | 0.9541 | 0.9623 | 0.8411 | 0.8833 |
| `prosit-2026-metamorpheus` | 20, 28, 35, 41 | 4 | 2432 | 0.9699 | 0.9804 | 0.9197 | 0.9408 |

Each entry compares a fitted spectrum with the same model's direct prediction at the requested normalized collision energy (NCE). Median and fifth-percentile spectral angles are calculated over precursor–energy pairs. One means perfect agreement. Prosit PTM1 and Lac use identical weights.

The eight-point grid is **20, 23, 26, 29, 32, 35, 38, 41**. AlphaPeptDeep missed the lower-tail thresholds, UniSpec missed both median and lower-tail thresholds and MetaMorpheus missed the median threshold. These accuracy measurements are advisory. To request eight evaluations, supply this JSON configuration.

```json
{"collision_energy":{"mode":"spline","grid":[20,23,26,29,32,35,38,41]}}
```

Use `--fast` to predict only the requested energy. Altimeter still supplies native curves in a single pass. MS²PIP still supplies a constant spectrum. In Python, omit `grid` for four evaluations or explicitly call `predict_splines(table, model="unispec", grid=[20, 23, 26, 29, 32, 35, 38, 41])`.

## Four-process FASTA builds

1. Digest the input and enumerate precursors once. Filter targets, prepare the requested decoys and assign shared spectrum IDs. Predict RT and optional IM once for each target. Each decoy inherits these values from its target.
2. Order the unique spectra once. Prepare shared Parquet row groups with batch boundaries, spectrum IDs, output indices, annotations and masses. Keep the b/y candidates supported by the reusable format, including valid zeros.
3. Start one local process per grid point, subject to the [CPU budget](threads.md#four-collision-energies-share-one-cpu-budget). With Prosit HCD these are NCE 20, 28, 34 and 41. Each process loads its own model once, visits **every batch at its assigned NCE** and writes one Float32 intensity per retained fragment. Each model keeps its own normalization rule.
4. Wait for all four processes and verify the block counts and checksums. Read the four intensity streams in grid order. Fit the existing nonnegative cubic spline in blocks of complete spectra and save the reusable library. Export evaluates the curve at the requested NCE and applies the engine’s ranking and filtering rules.

The four streams together need 16 bytes per retained fragment, in addition to the shared layout, precursor tables and output. The parent checks available space before launching workers. The check is an estimate. Allow additional space for intermediate files and engine export. The manifest records preparation, RT, IM when enabled, per-energy prediction, worker wall time and fit time. Preparation includes RT and IM. Fit time is part of the merge and save time. Concurrent worker times overlap.

This applies to default and explicit four-point fitted FASTA grids. Explicit longer grids follow the existing in-process fitting loop. Fixed-energy builds, `--fast`, Altimeter, MS²PIP and standalone prediction keep their own execution paths.

## Resume an interrupted build

After preparation, a failed worker leaves its log and the completed energies in a sibling workspace. For a reusable library named `predictions`, look in `predictions.work/ce-*/worker.log`. A direct engine build uses `<out-lib>.library.work`. Run the same command with `--resume`. For example, after a failed four-point Prosit build with staged weights, run

```sh
peptide-predictors library --fasta proteins.fasta --profile mumdia \
  --format parquet --prepare-for mumdia --ms2-model prosit-2020-hcd \
  --out-lib predictions --resume
```

The parent verifies the FASTA, calibration, settings, effective resource limits, predictor code, producer version, model weights and shared files. It reruns missing or invalid energies. The manifest records reused zero-based grid positions in `reused_ce_indices`. A changed request requires a fresh output. Only one process can own the workspace at a time.

A successful publish removes the workspace. If preparation never finished, start a fresh build. If only export failed, retry with `export --lib` on the published library. This needs neither the FASTA nor the model weights.

## How the grids were selected

The offline CPU experiment used [revision 0e3fe31](https://github.com/wolski/peptide-predictors/tree/0e3fe31c80c64d8e07790cc1a2bf359d6671a31e) and a frozen HYE precursor table with seed 493117. The earlier exploratory sequences were excluded. Different stripped sequences were reserved for tuning and confirmation. Each panel included unmodified or carbamidomethylated HYE peptides and added oxidized, phosphorylated and lactylated forms where supported. The study covered lengths 7–30, charges 2 and 3, and Lumos HCD settings where applicable.

The search fixed the endpoints at 20 and 41. It screened 60 pairs of integer interior energies with design condition number at most 30. Confirmation energies were excluded from the grid. Tuning scored 11 half-integer energies from 20.5 to 40.5 on 640 or 704 eligible precursors. Confirmation scored NCE **21, 24, 27, 30, 33, 36 and 39** on an independent panel. Results cover aligned intact b/y ions before top-N filtering.

The selection score weights median angle by 0.30, fifth percentile by 0.40, average energy-specific and subgroup fifth percentiles by 0.10 each, and mean top-12 overlap by 0.10. It subtracts half the mean absolute error after separate base-peak normalization. The original grid and then a shared grid were preferred within 0.001 of the maximum. This selected 20/28/34/41 for Prosit 40PTM in place of the marginally higher tuning score at 20/28/35/41.

Against the eight-sample fit, the preselected maximum losses were 0.010 median angle, 0.025 fifth percentile and 0.020 top-12 overlap. The allowed increase in mean absolute error was 0.005. No energy or charge, length or modification stratum with at least 32 precursors could lose more than 0.060 in fifth-percentile angle.

These are engineering thresholds for reproducing model predictions. They do not establish accuracy against measured spectra or a change in identification rates.
