# Configure a local prediction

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

This example enables only MS2. In a supplied `predictors` object, omitted or null tasks are disabled. Omitting the entire object enables DeepLC RT, AlphaPeptDeep MS2 and IM2Deep. Without a preset, selection limits default to null. The `orbitrap`, `astral` and `timstof` presets select Lumos, Astral and timsTOF respectively and share illustrative bounds. Adjust them to your acquisition. Switching the starting point replaces the current settings.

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

The runtime uses a local CPU. `batch_size` defaults to 128. `threads` sets OpenMP, MKL, OpenBLAS and TensorFlow CPU startup hints. Already initialized runtimes may retain their previous thread settings. `sort_by_length` accepts `auto`, `always` and `never`. Automatic mode sorts AlphaPeptDeep and MS²PIP globally and sorts Prosit 2026 when a sequence exceeds 30 residues.

## Python

```python
from pathlib import Path

from peptide_predictors.config import load_config
from peptide_predictors.workflow import predict

settings = load_config(Path("config.json").read_text(encoding="utf-8"))
report = predict(Path("precursors.parquet"), settings, dry_run=True)
```

For individual raw outputs, use `rt`, `ms2`, `im` or `splines` with input and output Parquet paths. Altimeter spline coefficients are available through the dedicated command.

## Spectral libraries

`peptide-predictors library --fasta proteins.fasta --out-lib targets.speclib.parquet` prepares target ions with protein-fasta and joins predicted spectra by precursor ID. The producer uses ProForma internally. The output follows the 29-column DIA-NN 2.7 fragment-level Parquet layout with UniMod labels. Binary `.speclib` files are a different format. The command creates a new file and refuses to replace an existing one.

- The default digest uses trypsin, zero missed cleavages, length 7–50, charges 2 and 3 and no automatic modifications. Use `--profile hye` for the frozen three-species selection. The help lists cleavage, modification, neutral mass, precursor charge and m/z options. Supply both charge limits together.
- The default models are DeepLC, AlphaPeptDeep and IM2Deep with Orbitrap fragment selection. A prediction JSON can apply further peptide and precursor filters. Command-line fragment m/z limits override JSON. The output path comes from `--out-lib`. Use a model-compatible range and supported modifications.
- RT and MS2 are required. The Parquet footer field `peptide-predictors` records RT scale, model hashes, selection counts and resolved settings. DeepLC is uncalibrated unless supplied with references. IM uses inverse mobility or zero when disabled. Relative intensity is scaled to the retained base peak. Export accepts b/y series with explicit charge or implicit charge one, including supported water and ammonia losses. Unsupported labels stop publication.
- Protein assignments use the eligible occurrences of each peptidoform. Protein groups list the mapped accessions. No decoys are generated. Each precursor starts with `Flags = 17` followed by `Flags = 1` for its remaining fragments. `Source.Id` is empty. Q-values, scores and quantification exclusions are zero. PTM confidence is one. These are prediction defaults and convey no experimental evidence.
