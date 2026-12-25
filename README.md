# Peptide predictors

Use a common Arrow API or a Parquet command line to predict retention, annotated MS2 spectra, collision-energy splines, CCS and inverse mobility on a local CPU. The [registry](src/peptide_predictors/weights.json) contains 22 model identifiers. It pins each file by SHA-256 and records provenance, supported tasks and the level of testing. The [measured thread recommendations](docs/guide/threads.md) use at most half the available cores per prediction job, with a minimum of one. Predictions never initiate a model download.

The [Linux CPU image](https://github.com/wolski/peptide-predictors/pkgs/container/peptide-predictors) supports x86-64 and ARM64. The predictor and [protein-fasta](https://github.com/anndata-omics-bridge/protein-fasta) use one Python 3.12 environment with Cyclopts 5. See [offline deployment](docs/docker.md).

## Generate a spectral library

After setup, put the verified Altimeter pack in `models/` and run the following command. DeepLC and IM2Deep use their installed weights. All prediction runs locally.

```sh
peptide-predictors library --fasta proteins.fasta \
  --cut 'K*,R*,!*P' --missed-cleavages 1 --min-pep-len 7 --max-pep-len 30 \
  --fixed-mod 'UniMod:4,57.021464,C' --var-mod 'UniMod:35,15.994915,M' --var-mods 1 \
  --min-pr-charge 2 --max-pr-charge 3 --min-pr-mz 390 --max-pr-mz 1010 \
  --predictor --gen-spec-lib --out-lib targets.speclib.parquet
```

Add `--dry-run` to count candidates without inference. Repeat `--fasta` for several inputs. The command accepts a subset of [DIA-NN options](https://github.com/vdemichev/DiaNN#command-line-reference). Prediction and generation are implicit. Use `--config` to select models or `--model-dir` to locate existing weights. See the [Parquet format and selection rules](docs/guide/index.md#spectral-libraries).

Select the output with `--format`. All three engine formats use the same digestion options and prediction JSON. Supply a new output path each time.

```sh
peptide-predictors library --fasta proteins.fasta --profile hye --format diann --out-lib targets.speclib.parquet
peptide-predictors library --fasta proteins.fasta --profile hye --format mumdia --out-lib paired
peptide-predictors library --fasta proteins.fasta --profile hye --format pioneer --out-lib search.poin
```

DIA-NN is the default and receives targets only. MuMDIA gets a native precursor and fragment Parquet pair. Pioneer gets a directory with serialized fragments and search indexes. Both native formats include independently predicted decoy spectra. The [CPU image](docs/docker.md) includes Julia and the pinned Pioneer fork. For native installations see the [Pioneer setup and spline example](docs/guide/index.md#pioneer).

The FASTA command now defaults to Altimeter. Every ordinary engine build also saves `<out-lib>.library`. Choose `--format parquet` to save only the reusable directory. Add `--prepare-for` for each paired format you will need. Exports use the saved data without model weights or the original FASTA.

```sh
peptide-predictors library --fasta proteins.fasta --profile hye --format parquet \
  --prepare-for mumdia --prepare-for pioneer --out-lib saved
peptide-predictors export --lib saved --format diann --nce 27 --out-lib day1.speclib.parquet
peptide-predictors export --lib saved --format mumdia --nce 30 --out-lib day2
peptide-predictors export --lib saved --format pioneer --out-lib day3.poin
peptide-predictors library --fasta proteins.fasta --profile hye --fast \
  --ms2-model alphapeptdeep --nce 30 --format diann --out-lib direct.speclib.parquet
```

Altimeter supplies native curves, the [model registry](docs/guide/sampling.md) chooses four or eight sampling energies for fitted models, and MS²PIP HCD2021 supplies fixed intensities. `--fast` uses one energy and writes only the requested engine output. See the [reuse and sampling guide](docs/guide/index.md#build-once-and-change-energy-offline).

## Local setup

Install a Python 3.12 environment. The initial install uses GitHub and a package index. For a disconnected machine, use the [offline wheel instructions](docs/models.md#install-the-fork-offline).

```sh
uv venv --python 3.12
uv pip install -c docker/constraints.txt -e '.[torch,prosit,compomics,ms2pip,alpha,test]'
.venv/bin/peptide-predictors models list
.venv/bin/peptide-predictors models verify deeplc im2deep
```

DeepLC and IM2Deep use the files in their installed packages. All other models use the directory selected by `--model-dir`, then `PEPTIDE_MODELS`, then `models` in the working directory. The external pack is separate from Git and the container image. Choose a persistent directory and set `PEPTIDE_MODELS` to share one copy across environments.

```sh
# Explicit download from the registered public source
.venv/bin/peptide-predictors models download prosit-2025-40ptm prosit-2025-40ptm-irt

# Offline transfer from an existing model pack
.venv/bin/peptide-predictors models download --all --source /path/to/pack --model-dir ./models
.venv/bin/peptide-predictors models verify --all
```

Only the download command without a local source uses the network. Existing files must pass verification and are never replaced. UniSpec and Prosit 2020 HCD require our local CPU exports. An online download of all models into an empty directory reports these missing files. See [model sources and test evidence](docs/models.md). The verification column concerns file integrity. The validation column distinguishes numerical comparisons from execution checks.

## JSON configuration and offline editor

From the project directory, run the following commands in an environment with the package installed.

```sh
peptide-predictors config ui
peptide-predictors config init --preset orbitrap > config.json
peptide-predictors config schema > schema.json
peptide-predictors config validate config.json --resolved
peptide-predictors predict precursors.parquet --config config.json --dry-run
```

The editor runs from a single local HTML file. It provides a live JSON preview, model compatibility checks, weight availability and three editable instrument presets. Export from the editor or initialize from the CLI. Skip the initialization command when using an exported file.

The dry run validates the selected rows and checks local weights without opening a model. On a prediction host, omit `--dry-run` to write one Parquet file per enabled task, resolved settings and a run manifest. See the [configuration guide](docs/guide/index.md) for selection order, units, precedence and a Python example.

## Python and CLI

```python
import pyarrow as pa
from peptide_predictors import predict_im, predict_ms2, predict_rt, predict_splines

precursors = pa.table(
    {
        "id": ["p1", "p2"],
        "peptidoform": ["AAAAAA", "RHKDESTNQC[UNIMOD:4]GPAVILM[UNIMOD:35]FYW"],
        "charge": [3, 3],
        "precursor_mz": [149.0850256, 823.3877051],
        "nce": [25.0, 27.0],
        "instrument": ["Lumos", "Lumos"],
        "fragmentation": ["HCD", "HCD"],
    }
)
rt = predict_rt(precursors, model="deeplc")
mobility = predict_im(precursors, model="im2deep")
splines = predict_splines(precursors)
spectra = predict_ms2(precursors, model="prosit-2025-40ptm")
```

```sh
.venv/bin/peptide-predictors rt precursors.parquet rt.parquet --model deeplc
.venv/bin/peptide-predictors im precursors.parquet mobility.parquet --model im2deep
.venv/bin/peptide-predictors splines precursors.parquet splines.parquet
.venv/bin/peptide-predictors ms2 precursors.parquet peaks.parquet --model unispec
```

For calibrated DeepLC RT in minutes, provide a separate Arrow table of reference peptidoforms and measured `rt_minutes` via `calibration=` or a Parquet file via `--calibration`. The adapter fits the reference once per request. Without it, DeepLC returns the native PXD005573_mcp output. Do not interpret it as an observed time on your gradient.

## Contract

Supply unique, nonempty string or integer IDs in `id` and uppercase `peptidoform` strings with explicit UniMod tags such as `M[UNIMOD:35]`. Batches default to 128 peptides. Both interfaces validate every row before loading weights. The full input and output remain in memory. The CLI refuses to overwrite output.

AlphaPeptDeep and MS²PIP sort the entire request by residue count before batching. Prosit 2026 MetaMorpheus does so only if at least one peptide exceeds 30 residues. Modification tags do not count toward peptide length. Both interfaces restore the original input order and preserve the fragment order within each precursor. Changing batch composition can introduce small floating-point differences.

| Identifier | Tasks | Extra | Inputs beyond ID and peptidoform |
|---|---|---|---|
| `deeplc` | RT | compomics | 2–60 residues |
| `im2deep` | IM | compomics | 2–60 residues, charge 1–6, positive precursor_mz |
| `chronologer` | RT | torch | 2–50 residues |
| `altimeter` | splines, MS2 | torch | 2–40 residues, charge 1–7, 6 < nce < 55 for MS2 |
| `unispec` | MS2 | torch | 2–40 residues, nce, instrument and charge. Lumos 1–8, QE/QEHFX/Elite 2–5, Velos 2–4 |
| `prosit-2020-hcd`, `prosit-2023-timstof` | MS2 | prosit | 2–30 residues, charge 1–6, nce |
| `prosit-2024-ptm`, `prosit-2025-40ptm`, `prosit-2025-22ptm`, `prosit-2025-ptm1`, `prosit-2025-ptm2`, `prosit-2025-lac` | MS2, append `-irt` for RT | prosit | 2–30 residues. For MS2 supply charge 1–6, nce and fragmentation (HCD or CID). PTM1 and lac MS2 also require instrument (Lumos, Astral or Eclipse) |
| `prosit-2026-metamorpheus` | MS2 | torch | 2–50 residues, charge 1–6, nce, fragmentation (HCD or CID) |
| `ms2pip-hcd2021` | MS2 | ms2pip | 4–100 residues, charge 1–6. Model uses fixed settings |
| `alphapeptdeep` | RT, MS2, IM | alpha | 2–60 residues. MS2 and IM need charge 1–6. MS2 needs nce and instrument. IM needs positive precursor_mz |

Supply normalized collision energy in percent strictly between 0 and 100 unless the model has a narrower range. These checks do not establish accuracy across the full range. See [accepted modifications and limitations](docs/models.md).

Output tables keep the input ID type. RT adds `rt` with its scale in schema metadata. IM adds `ccs` in Å² and `predicted_im` in V·s/cm² (1/K₀). Spectra add `annotation`, `mz`, linear `intensity` and `nce` (null for MS²PIP). Splines add the ion index, annotation, m/z, four coefficients and eight knots. Metadata records model, version, source, weight hashes, validation status and task settings.

## Tests

The [offline length-sorting benchmark](benchmarks/README.md) compares end-to-end prediction times and output agreement across all 25 model and task combinations on an Apple M4 Pro. Its shared cohort covers lengths 7–30. The [long-peptide check](docs/models.md#length-sorting) also exercises the 40- and 50-residue padding groups in Prosit 2026.

Run `.venv/bin/python -m pytest -m 'not models'` for input and registry checks. For the full suite, use the [offline Mac procedure](docs/models.md#offline-mac-check). The shared Prosit 2024 and 22-PTM iRT checkpoint has one explicit expected failure against the original 10⁻⁶ threshold. Altimeter computes each immonium mass independently of earlier annotations, which changes 51 values in the public fixture.


## Development checks

The [FGCZ Python template](https://github.com/fgcz/fgcz_python_project_template) provides the conventions for uv builds, Cyclopts, Loguru, strict Pyright, Ruff, deptry, pytest, pre-commit and MkDocs. The combined AlphaPeptDeep and TensorFlow lock targets Python 3.12. Keep the development environment separate from the installation containing all model extras.

```sh
export UV_PROJECT_ENVIRONMENT=.venv-check
uv sync --frozen --group docs --python 3.12
uv run --frozen pre-commit run --all-files
uv run --frozen pre-commit run --hook-stage pre-push --all-files
```

With a populated cache, set `UV_OFFLINE=1`. The hooks run the non-model suite and enforce strict types and full line and branch coverage for the four JSON workflow modules. The [browser test](tests/editor.cjs) uses a locally installed Playwright and Chromium only in development. Pass a generated HTML path and an empty scratch directory to `node tests/editor.cjs`. No Node.js installation is required by the editor itself.
