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

1. Digest the FASTA and enumerate precursors once. Apply the requested model filters and preserve the selected target IDs.
2. With sufficient [CPU and memory](threads.md#one-budget-for-the-library), launch RT, optional IM and all four MS2 workers. RT and IM read the selected targets independently. While their models load, the parent pairs targets and decoys, assigns spectrum IDs and orders unique spectra.
3. The parent writes the ordered inputs and fragment layout in numbered Parquet blocks. It publishes a descriptor only after closing and hashing both files. Each MS2 worker loads its model once and evaluates every available block at one NCE. For Prosit HCD these are 20, 28, 34 and 41. A worker waits for the next block until the final index arrives.
4. Verify the streams and fit the existing nonnegative cubic spline in grid order, even if RT or IM is still running. The fit uses complete spectra. Each fragment retains its normal model-specific normalization.
5. Match the property results to target IDs. Each decoy inherits its target’s values. Validate all tables and publish the library together. Export evaluates the curve at the requested NCE and applies the engine’s ranking and filtering rules.

Each energy stores one Float32 per fragment in the order of the shared layout. A sealed layout checksum and per-block digests protect positional alignment. Disk usage depends on Parquet compression. Allow additional space for the layout, precursor tables and output. The parent estimates remaining disk needs while producing blocks. Worker times overlap. The preparation time covers pairing and startup. Fit time is included in merge and save time.

Native Altimeter, MS²PIP, fixed-energy builds and explicit longer grids use one MS2 path alongside the property workers. Fast exports use temporary storage and cannot resume. Standalone prediction is unchanged.

## Share a digest between libraries

For multiple models, run the following once in the same environment as library generation. Keep the original FASTA accessible at the recorded path. The receipt binds the producer version and manifest to the dataset. Generating the digest needs no model weights.

```sh
python -m protein_fasta.cli precursors --fasta proteins.fasta --profile mumdia \
  --min-pep-len 7 --max-pep-len 30 --missed-cleavages 1 \
  --min-pr-charge 1 --max-pr-charge 4 --min-pr-mz 300 --max-pr-mz 1800 --out digest
python -c 'from pathlib import Path; from peptide_predictors.prepared import receipt; receipt(Path("digest"))'
```

With local model weights installed, use a separate output directory for each model. Replace the model and output name for each additional build.

```sh
peptide-predictors library --digest-dir digest --shared-cache cache \
  --format parquet --prepare-for mumdia --ms2-model prosit-2020-hcd \
  --out-lib predictions
```

Use either a FASTA with digestion options or a prepared directory. Each model still applies its own filters. A shared cache elects one writer for an identical selection or property calculation. Different ordered inputs, calibration, weights, predictor settings, batch sizes or worker widths prevent prediction reuse. Keep the digest and cache outside the library workspaces until all builds finish.

## Resume an interrupted build

After preparation, a failed worker leaves its log and the completed energies in a sibling workspace. For a reusable library named `predictions`, look in `predictions.work/ce-*/worker.log`. A direct engine build uses `<out-lib>.library.work`. Run the same command with `--resume`. For example, after a failed four-point Prosit build with staged weights, run

```sh
peptide-predictors library --fasta proteins.fasta --profile mumdia \
  --format parquet --prepare-for mumdia --ms2-model prosit-2020-hcd \
  --out-lib predictions --resume
```

The parent verifies the FASTA, calibration, settings, effective resource limits, predictor code, producer version, model weights and shared files. The version 4 workspace stores independent RT, IM, layout, per-energy and fragment results. Missing or damaged prediction outputs are recomputed. A failed RT worker can reuse a finished fit on restart. Older checkpoints require a fresh destination. Inspect `*.progress.json` inside the workspace for each stage’s PID, thread count, state and completed rows. Cancellation leaves a separate `cancelled.json`. The manifest records reused zero-based grid positions in `reused_ce_indices`. A changed request requires a fresh output. Only one process can own the workspace at a time.

A successful publish removes the workspace. If preparation never finished, start a fresh build. If only export failed, retry with `export --lib` on the published library. This needs neither the FASTA nor the model weights.

## How the grids were selected

The offline CPU experiment used [revision 0e3fe31](https://github.com/wolski/peptide-predictors/tree/0e3fe31c80c64d8e07790cc1a2bf359d6671a31e) and a frozen HYE precursor table with seed 493117. The earlier exploratory sequences were excluded. Different stripped sequences were reserved for tuning and confirmation. Each panel included unmodified or carbamidomethylated HYE peptides and added oxidized, phosphorylated and lactylated forms where supported. The study covered lengths 7–30, charges 2 and 3, and Lumos HCD settings where applicable.

The search fixed the endpoints at 20 and 41. It screened 60 pairs of integer interior energies with design condition number at most 30. Confirmation energies were excluded from the grid. Tuning scored 11 half-integer energies from 20.5 to 40.5 on 640 or 704 eligible precursors. Confirmation scored NCE **21, 24, 27, 30, 33, 36 and 39** on an independent panel. Results cover aligned intact b/y ions before top-N filtering.

The selection score weights median angle by 0.30, fifth percentile by 0.40, average energy-specific and subgroup fifth percentiles by 0.10 each, and mean top-12 overlap by 0.10. It subtracts half the mean absolute error after separate base-peak normalization. The original grid and then a shared grid were preferred within 0.001 of the maximum. This selected 20/28/34/41 for Prosit 40PTM in place of the marginally higher tuning score at 20/28/35/41.

Against the eight-sample fit, the preselected maximum losses were 0.010 median angle, 0.025 fifth percentile and 0.020 top-12 overlap. The allowed increase in mean absolute error was 0.005. No energy or charge, length or modification stratum with at least 32 precursors could lose more than 0.060 in fifth-percentile angle.

These are engineering thresholds for reproducing model predictions. They do not establish accuracy against measured spectra or a change in identification rates.
