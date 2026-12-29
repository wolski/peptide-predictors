# Configuration and library exports

For the shortest route from FASTA to a search, choose the [MuMDIA](../mumdia.md) or [Pioneer.jl](../pioneer.md) integration guide. Use this page to configure individual prediction tasks, filter fragments or prepare several library formats.

## Edit a configuration

Run `peptide-predictors config ui` to open a single HTML file in your browser. Load a JSON file or choose a starting point, edit the settings and export JSON. No server or internet connection is needed. The editor cannot access raw data or run predictions.

```sh
peptide-predictors config ui --no-open --output editor.html
peptide-predictors config init --preset astral > config.json
peptide-predictors config schema > schema.json
peptide-predictors config validate config.json --resolved
peptide-predictors predict precursors.parquet --config config.json --dry-run
```

The HTML file includes a snapshot of locally present weight files. Recreate it after installing models. Use `--model-dir` on `config ui` and `predict` for an external pack. Both commands also read `PEPTIDE_MODELS` and otherwise use `./models`. Availability does not establish integrity or the presence of every optional CPU runtime.

## A small configuration

```json
{
  "schema_version": 1,
  "predictors": {
    "ms2": {"model": "prosit-2026-metamorpheus"}
  },
  "peptides": {"min_length": 7, "max_length": 50, "min_mass_da": 500, "max_mass_da": 5000},
  "precursors": {"charges": [2, 3], "min_mz": 390, "max_mz": 1010},
  "instrument": {"name": "Lumos", "fragmentation": "HCD", "nce": 30},
  "fragments": {
    "ion_types": ["b", "y"],
    "charges": [1, 2],
    "min_mz": 150, "max_mz": 2020,
    "normalization": "base_peak",
    "min_relative_intensity": 0.01,
    "min_fragments": 4,
    "top_n": 12
  },
  "output": {"directory": "results"}
}
```

This example enables only MS2. In a supplied `predictors` object, omitted or null tasks are disabled. Omitting the entire object enables DeepLC RT, Altimeter MS2 and IM2Deep. Without a preset, selection limits default to null, and `library` replaces null fragment limits with its own defaults. The `orbitrap`, `astral` and `timstof` presets select AlphaPeptDeep with Lumos, Astral and timsTOF respectively. They use NCE 30, 30 and 35 and share illustrative bounds. Adjust them to your acquisition. Switching the starting point replaces the current settings.

Use `config validate` for authoritative Pydantic validation of version, keys, types, bounds and model compatibility. JSON Schema supports editors but does not express every dependency between fields. Use `predict --dry-run` to also read the input and optional calibration Parquet, validate all selected rows against each adapter and verify weight hashes. A dry run never opens a model or creates the output directory.

## Input and selection

Each input row has a unique string or integer `id` and an uppercase `peptidoform` with explicit UniMod tags. Supply one row per charge state and include integer `charge` for MS2 or mobility. Use the library command below for FASTA input. The editor lists supported UniMod IDs per model.

- The length filter counts residues. Neutral mass in Da includes water and the local monoisotopic modification shifts. Unknown shifts raise an error when a calculation needs them.
- Precursor selection uses the input `precursor_mz` column when supplied. Otherwise, if needed, it computes m/z from the modified neutral mass and the number of protons matching `charge`. All mass and m/z intervals are inclusive.
- For MS2, `instrument`, `fragmentation` and `nce` columns override the respective defaults. NCE is a percentage. MS²PIP HCD2021 uses its fixed energy. A model only consumes the fields it supports.
- Set `predictors.rt.calibration` to a reference Parquet containing `peptidoform` and `rt_minutes` for calibrated DeepLC output. Uncalibrated RT uses the model’s native scale. IM includes CCS and inverse mobility.
- Fragment eligibility uses m/z, series, charge and neutral loss. A null loss list permits all model losses. An empty list keeps intact ions. A nonempty list permits intact ions and losses involving only the selected species. The editor offers H2O and NH3 where supported.
- The relative threshold uses the strongest eligible peak per precursor. Native intensities are preserved unless `base_peak` is requested. Ranking uses stable intensity order with native order for ties. A precursor with no retained peaks or fewer than `min_fragments` is removed from all outputs.
- Configured MS2 selection considers all valid UniSpec and Altimeter candidates before ranking. This can cost more memory and time. Without selection, the adapters retain their native 200-candidate limit. The raw task commands retain their existing behavior.

## Execute on a prediction host

```sh
peptide-predictors predict precursors.parquet --config config.json --model-dir models
```

Paths are relative to the current working directory. The target directory must be new. It receives one Parquet file per task, the resolved `config.json` and `manifest.json` with model versions, weight digests, input and output hashes, row counts and exclusions. Output rows retain the original ID type and precursor order. Join to the input on `id`.

The runtime uses a local CPU. Omit `runtime.batch_size` or set it to `null` for [model-specific FASTA batches](threads.md#library-batch-sizes) and 128 rows in standalone prediction. A positive integer sets the batch size for all enabled tasks. Leave `runtime.threads` at `null` for the [measured per-model CPU settings](threads.md). Positive integer overrides and automatic settings both respect the half-core ceiling. Use `--dry-run` to inspect the resolved counts. `sort_by_length` accepts `auto`, `always` and `never`. Automatic mode sorts AlphaPeptDeep and MS²PIP globally and sorts Prosit 2026 when a sequence exceeds 30 residues.

## Python

```python
from pathlib import Path

from peptide_predictors.config import load_config
from peptide_predictors.workflow import predict

settings = load_config(Path("config.json").read_text(encoding="utf-8"))
report = predict(Path("precursors.parquet"), settings, dry_run=True)
```

For individual raw outputs, use `rt`, `ms2`, `im` or `splines` with input and output Parquet paths. The raw `splines` command accepts any MS2 model with the model's required input columns except NCE. The default is Altimeter's original ranked output. Other conditioned models use the default grid and the fixed-energy model returns scalar intensities.

## Collision energy

Both `predict` and `library` accept the same `collision_energy` settings. The offline editor exposes the mode, grid and ranking rule. With `auto`, the FASTA `library` command saves curves for energy-dependent models, while `predict` on a precursor table returns scalar intensities. Choose `spline` explicitly to keep curves with `predict`. Select `fixed` to store one intensity per ion even with Altimeter. For a fixed spectrum at NCE 29, use `"collision_energy": {"mode":"fixed","nce":29}`. The NCE is an input to library generation. Experimental collision-energy calibration and rescoring are outside the scope of this package.

```json
{
  "predictors": {"rt":{"model":"deeplc"}, "ms2":{"model":"alphapeptdeep"}},
  "collision_energy": {
    "mode": "spline",
    "grid": [20,23,26,29,32,35,38,41],
    "reference_nce": 30,
    "ranking": "area"
  },
  "fragments": {"ion_types":["b","y"], "neutral_losses":[], "charges":[1,2], "top_n":12}
}
```

This example sets the eight-point grid explicitly. The [FASTA sampling defaults](sampling.md) depend on the selected predictor. Optional `reference_nce` in spline mode or `nce` in fixed mode overrides `instrument.nce`. An input table's NCE column still takes precedence. Use a strictly increasing grid covering the reference and, for fitted Pioneer libraries, NCE 21 through 40. Fit grids need at least four independent points.

| MS2 model | Result in spline mode |
|---|---|
| Altimeter | One inference supplies four native coefficients per fragment and eight shared knots |
| Prosit variants, AlphaPeptDeep, UniSpec | One evaluation per grid point, followed by a nonnegative least-squares fit to four cubic B-spline coefficients. The default grid uses the Altimeter knots. Other grids rescale the knot spacing to their endpoints |
| MS²PIP HCD2021 | One constant intensity. The model ignores collision energy |

The `area` setting ranks and thresholds fragments by their trapezoidal mean intensity across the grid. `reference` uses intensity at the selected NCE. Eligibility uses the supplied ion and mass constraints. The Parquet `intensity` column gives the reference value. The optional `energy_score` column gives the mean. Curve coefficients retain the model scale even when reference intensities use base-peak normalization. The manifest reports `fixed`, `native` or `fitted` and the ranking rule actually used.

In spline mode, `predict` saves the curves of energy-dependent models in the MS2 Parquet file. To evaluate the retained ions in native units without loading the model again, use the following Python API.

```python
import pyarrow.parquet as pq
from peptide_predictors import evaluate_intensity

peaks = pq.read_table("results/ms2.parquet")
at_27 = evaluate_intensity(peaks, 27)
```

For a scalar table, `evaluate_intensity` simply returns the stored values. A fixed library from an energy-dependent model can only be exported at its original NCE. Fitted curves reject extrapolation outside the training grid. The Pioneer writer keeps the curves. DIA-NN and MuMDIA store only the selected reference intensity, normalized per precursor. Ordinary FASTA builds save the reusable library alongside the engine output.

## Spectral libraries

Use `peptide-predictors library --fasta proteins.fasta --profile hye --format diann --out-lib targets.speclib.parquet`. Repeat `--fasta` to combine inputs. The command refuses to overwrite a file or directory. `--dry-run` counts target candidates before the limits shown under `filters` and before decoy pairing. Its `problems` list names missing weights, modifications that a model cannot predict and existing outputs. The command then exits with code 2.

| Option | Role |
|---|---|
| `--profile` | Select a digest, including charges and modifications. The HYE profile selects human, yeast and E. coli and excludes `Cont_` entries. It uses trypsin, 7–30 residues, fixed carbamidomethyl C, charges 2 and 3, and precursor m/z 390–1010 |
| `--config` | Supply prediction JSON. FASTA defaults are DeepLC, Altimeter and IM2Deep with Orbitrap fragment selection. RT and MS2 are required. Fragment limits left out or set to null keep their library defaults. Model filters can further reduce the digest |
| `--format` | Required. Choose `diann`, `mumdia`, `pioneer` or `parquet` independently of the digest. For example, `--profile mumdia` selects digestion settings and leaves the output format unchanged |
| `--resume` | [Restart an interrupted four-point fit](sampling.md#resume-an-interrupted-build) using the original arguments |
| `--out-lib` | Set a new file for DIA-NN or a new directory for MuMDIA, Pioneer or reusable Parquet |

Fresh FASTA builds use **7–30 residues, one missed cleavage, precursor charges 1–4 and precursor m/z 300–1,800**, inclusive. These defaults apply without a profile and with `--profile default` or `--profile mumdia`. The profile still determines enzyme and modifications. Without a profile, the digest uses trypsin and fixed carbamidomethyl C. Use `--empty-fixed-mod` for unmodified cysteine, which Altimeter, UniSpec, Prosit 2020 HCD and Prosit 2023 timsTOF reject. DIA-NN advises a minimum charge of 2 for timsTOF data unless the acquisition selects charge 1 precursors. The frozen `hye` profile keeps zero missed cleavages and its original limits. Explicit flags override defaults. A prepared digest keeps its saved settings.

The producer keeps ProForma ions and eligible protein origins. Each library records the model versions and hashes, settings, counts and RT scale. DeepLC is uncalibrated unless supplied with references. Precursor metadata stays in memory. Fragment selection streams complete spectrum groups. Packing orders spectra once. Paired writers use temporary space for retained fragments. Allow space for both targets and decoys, intermediate files and the final library.


### Predict broadly and export a subset

Choose the largest precursor set you expect to need when running `library`. A later `export` can narrow it and choose an energy without the FASTA, weights or prediction runtimes. This example uses Altimeter and requires staged weights only for the first command.

```sh
peptide-predictors library --fasta proteins.fasta --profile mumdia \
  --format parquet --ms2-model altimeter --prepare-for mumdia \
  --min-pep-len 5 --max-pep-len 40 --missed-cleavages 1 \
  --min-pr-charge 1 --max-pr-charge 5 --min-pr-mz 300 --max-pr-mz 1800 \
  --out-lib predictions

peptide-predictors export --lib predictions --format mumdia \
  --min-pep-len 7 --max-pep-len 30 --min-pr-charge 1 --max-pr-charge 4 \
  --min-pr-mz 300 --max-pr-mz 1800 --nce 30 --out-lib mumdia30
```

| Setting | Prediction | Export |
|---|---|---|
| FASTA, enzyme, missed cleavages and modifications | Define the available chemical forms | Inherited |
| Peptide length, charge and precursor m/z | Define the candidate set, subject to model limits | Optional inclusive bounds on the targets |
| Energy | Save a curve or a fixed spectrum | Evaluate within the supported domain |
| Fragment m/z and ranking | Supply defaults | Override with `--min-fr-mz`, `--max-fr-mz`, `--top-n`, `--min-fragments` and `--min-relative-intensity` |

Omitted precursor bounds inherit the saved coverage. The Prosit 2020 HCD and Prosit 2025 40PTM models cap length at 30 even when the digest includes longer peptides. Export rejects wider limits, unavailable charge states, empty selections and unsupported energies. For example, a library predicted at charges 2 and 3 needs new predictions to include 1 and 4.

Export counts residues without modification tags and applies charge and m/z limits to targets before ranking fragments. Each linked decoy follows its target. DIA-NN uses targets alone. The saved library remains unchanged. Write every export to a new destination.

The export report preserves `digest` and model exclusions under `excluded`. The `export_selection` section gives prediction bounds, observed charges, requested and resolved limits, and the number of targets selected and excluded. For paired formats, subtract `unpairable_targets` and `filtered_pairs` from `selected_targets` to obtain final `targets`. For DIA-NN subtract `filtered_targets`. The reported `precursors` includes the surviving decoys.

### Build once and change energy offline

The default FASTA workflow uses DeepLC, Altimeter and IM2Deep. To use AlphaPeptDeep for MS2, add `--ms2-model alphapeptdeep`. An explicit JSON model still takes effect. `predict` and `config init` use the same default models. In the offline editor, choose **Library · Altimeter** and open **Runtime** for the FASTA options.

```sh
peptide-predictors library --fasta proteins.fasta --profile hye \
  --format parquet --prepare-for mumdia --prepare-for pioneer --out-lib predictions
peptide-predictors export --lib predictions --format diann --nce 27 --out-lib n27.speclib.parquet
peptide-predictors export --lib predictions --format mumdia --nce 30 --out-lib paired30
peptide-predictors export --lib predictions --format pioneer --nce 30 --out-lib native.poin
```

Preparing Pioneer decoys requires [Julia and the pinned Pioneer project](#pioneer) at build time. Targets are always available to DIA-NN. A paired writer requires its own predicted decoys. Request each one at build time with `--prepare-for`. Choosing an engine at build time includes that engine automatically. For an engine build, the reusable directory is `<out-lib>.library`. If export fails after the reusable directory is published, retry with `export --lib` using that directory. A Parquet-only build uses exactly the directory named by `--out-lib`.

The [compact version 2 layout](stages.md#reuse-a-compact-library) stores precursors, target properties and the fragment index separately. The index locates each spectrum in aligned Parquet row groups of Float64 masses, annotation codes and Float32 signals. Protein and digestion mappings stay in `proteins.parquet`, `origins.parquet` and `occurrences.parquet`. The shared knots, checksums, weight hashes, settings and exclusions live in `manifest.json`. Only supported b/y candidates with intact, water-loss or ammonia-loss annotations enter the reusable library.

`export` reads the directory without FASTA or model weights. It verifies the files, evaluates the selected energy and reapplies fragment limits, ranking and base-peak normalization. Override `--min-fr-mz`, `--max-fr-mz`, `--top-n`, `--min-fragments` or `--min-relative-intensity` without new predictions. Use a destination outside the source directory.

| MS2 predictor | Default library build | `--fast` |
|---|---|---|
| Altimeter | Retain native cubic curves from one pass | Evaluate once at the requested NCE |
| Prosit, AlphaPeptDeep and UniSpec | Fit four coefficients on the shared eight knots using the [model-specific sampling grid](sampling.md) | Predict only the requested NCE |
| MS²PIP HCD2021 | One spectrum independent of NCE | Same fixed spectrum |

Every fitted model defaults to [four independent energy workers](sampling.md#four-process-fasta-builds). Eight samples require an explicit grid. Check the effective grid with `library --dry-run`. NCE 30 is evaluated from the fitted curve without an additional model call. Fits reject extrapolation. Override sampling with any strictly increasing, full-rank grid of at least four points starting at 20 and ending at 41. For example, the following JSON requests eight evaluations and both decoy sets.

```json
{
  "predictors": {"rt": {"model": "deeplc"}, "ms2": {"model": "prosit-2020-hcd"}, "im": {"model": "im2deep"}},
  "library": {"prepare_for": ["mumdia", "pioneer"]},
  "collision_energy": {"mode": "spline", "grid": [20, 23, 26, 29, 32, 35, 38, 41]}
}
```

For one direct engine output, add `--fast` or set `"library": {"fast": true}`. This skips fitting and reusable storage, and rejects an explicit fit grid, extra decoy sets or Parquet-only output. To **save** a single-energy prediction, use `--format parquet` and `"collision_energy": {"mode":"fixed","nce":29}` without `--fast`. A saved spectrum from an energy-dependent model can only be exported at its original NCE. MS²PIP remains independent of energy.

### DIA-NN

The 29-column DIA-NN 2.7 Parquet layout uses UniMod labels. Binary `.speclib` is a separate format. The Parquet footer field `peptide-predictors` holds the run metadata. IM is inverse mobility or zero when disabled. Relative intensity is scaled to the retained base peak. Export accepts b/y series with explicit charge or implicit charge one, including supported water and ammonia losses.

DIA-NN generates its own search decoys. The writer emits targets only with `Decoy = 0`, `Flags = 17` for the first retained fragment per precursor and `Flags = 1` for the rest. `Source.Id` is empty. Q-values, scores and quantification exclusions are zero. PTM confidence is one. These are prediction defaults and convey no experimental evidence.

### MuMDIA

```sh
peptide-predictors library --fasta proteins.fasta --profile hye --format mumdia --out-lib paired
```

Supply `paired/lib_precursors.parquet` and `paired/lib_fragments.parquet` together. See [how to run MuMDIA with these files](../mumdia.md#search-on-the-mumdia-host). The precursor table is ordered by target m/z. Each decoy retains the target's charge, protein annotations, precursor m/z, RT and optional mobility. The writer marks its protein and peptidoform with `DECOY_` after inference. Fragments have their own m/z and predicted intensities. Cardinality counts distinct target precursors per 0.01 Da bin, so a bin containing only decoys has cardinality zero.

The MuMDIA writer uses C-terminal-preserving reversal with deterministic shuffle retries. Both paired formats avoid I/L-equivalent collisions, move localized modifications with their residues and predict intact b/y spectra with the same model for both members. If a pair cannot be formed or one partner fails fragment selection, the writer drops the entire pair. See `manifest.json` for unpairable targets and filtered pairs. Charges and modification variants share a permutation per stripped sequence.

When the compact spectrum order agrees with the projected target masses, MuMDIA export writes one temporary Parquet stream of retained fragments. During that pass it counts distinct targets in each bin. The second pass adds global cardinality and renders native columns without recomputing intensities. Check for `"fragment_writer": "ordered"` in the export manifest. Version 1, direct fast builds and a different projected order use the bounded range sorter. Both paths preserve the two native schemas and candidate order.

### Pioneer

```sh
peptide-predictors library --fasta proteins.fasta --profile hye --format pioneer --out-lib search.poin
```

Use the CPU image or prepare the [pinned Pioneer project](https://github.com/wolski/Pioneer.jl/tree/cd89324bd14d385fbc7279dab8d732f6ade8c8a8) once while connected. The other formats run without Julia.

```sh
git clone https://github.com/wolski/Pioneer.jl.git Pioneer.jl-wolski
git -C Pioneer.jl-wolski checkout --detach cd89324bd14d385fbc7279dab8d732f6ade8c8a8
export PIONEER_PROJECT="$PWD/Pioneer.jl-wolski"
julia --startup-file=no --project="$PIONEER_PROJECT" -e 'using Pkg; Pkg.instantiate(); using Pioneer'
```

Run with Julia 1.12.5 on PATH and keep `PIONEER_PROJECT` set for native use. The CLI calls the fork locally for seeded residue shuffling, partner indexing and native serialization. No Koina connection is required. Search with the same fork and Julia version. The writer reopens both the 5 Da and 10 Da main and presearch indexes through SearchDIA before publication.

Use fully specific digestion. Pioneer's compact representation holds precursor charges up to 7, fragment charges up to 3, ranks up to 31 and positions up to 63. The selected model can have tighter restrictions. Altimeter curves are retained by default. To use Chronologer for RT, stage the Altimeter and Chronologer packs and supply this JSON with `--config`.

```json
{
  "predictors": {"rt": {"model": "chronologer"}, "ms2": {"model": "altimeter"}},
  "fragments": {"ion_types": ["b", "y"], "charges": [1, 2], "top_n": 12, "min_fragments": 4}
}
```

Pioneer ranks curves by area across the grid by default. Set `"collision_energy": {"mode":"spline", "ranking":"reference"}` to rank at the requested NCE. Fixed predictions always use the reference intensity. See [collision energy](#collision-energy). Both native and fitted libraries share the same Julia evaluator. A reload check compares the leading peak against Python at three NCE values.
