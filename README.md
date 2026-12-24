# Peptide predictors

Predict peptide retention and annotated MS2 spectra on a local CPU. The Python API takes Arrow tables, and the command line reads and writes Parquet. Every model loads from disk and checks its SHA-256 digest before inference. Inference needs no network access, service, container or GPU.

This development version has been tested on Apple Silicon with Python 3.11. Its first supported input is a batch of peptidoforms. FASTA digestion, ion mobility, complete library assembly, search-engine export and Linux and Windows verification remain open.

## Run locally

Use the prepared environment and [model pack](models/) in this checkout. The model pack is local and excluded from Git and the Python wheel. On another machine, copy it separately, install the wheel and the optional runtimes for the models you want. See [model provenance](docs/models.md) for the required files.

```python
import pyarrow as pa
from peptide_predictors import predict_rt, predict_ms2, predict_splines

precursors = pa.table({
    "id": ["p1", "p2"],
    "peptidoform": ["AAAAAA", "RHKDESTNQC[UNIMOD:4]GPAVILM[UNIMOD:35]FYW"],
    "charge": [3, 3],
    "nce": [25.0, 27.0],
    "instrument": ["Lumos", "Lumos"],
})

rt = predict_rt(precursors)
splines = predict_splines(precursors)
spectra = predict_ms2(precursors, model="altimeter")
```

Use the same table for all predictors. Only columns needed by the selected model are read. The stable ID links predictions back to the input and its metadata. Set `model_dir` to select a different local pack. The default is the directory named `models` under the working directory.

```sh
.venv/bin/peptide-predictors rt precursors.parquet rt.parquet
.venv/bin/peptide-predictors splines precursors.parquet splines.parquet
.venv/bin/peptide-predictors ms2 precursors.parquet peaks.parquet --model unispec
```

Use `--model-dir` for a separate model directory. The CLI refuses to overwrite an existing output. Both interfaces validate all inputs before inference. Batches default to 128 precursors. The current implementation keeps the whole input and output tables in memory.

## Contract

Supply a unique, nonempty string or integer `id` and an uppercase `peptidoform`. Use the 20 standard residues and explicit ProForma UniMod tokens such as `M[UNIMOD:35]`. The first MS2 profile accepts oxidized M and requires every C to be `C[UNIMOD:4]`. Other MS2 modifications fail with the row ID. Chronologer accepts the additional [residue-specific tokens](src/peptide_predictors/_koina/rt.py) and N-terminal acetylation or TMT labels.

| Method and model | Additional columns | Accepted inputs |
|---|---|---|
| `predict_rt` · `chronologer` | None | 2–50 residues |
| `predict_splines` · `altimeter` | `charge` | 2–40 residues, charge 1–7 |
| `predict_ms2` · `altimeter` | `charge`, `nce` | As above, 6 < NCE < 55 |
| `predict_ms2` · `unispec` | `charge`, `nce`, `instrument` | 2–40 residues, Lumos 1–8, QE/QEHFX/Elite 2–5, Velos 2–4 |
| `predict_ms2` · `prosit-2020-hcd` or `prosit-2023-timstof` | `charge`, `nce` | 2–30 residues, charge 1–6 |

Supply normalized collision energy in percent, strictly between 0 and 100 unless the model has a narrower interval. These are input checks. They do not establish accuracy over the full range.

The RT table contains `id` and `rt` on Chronologer's %ACN scale. MS2 rows carry `id`, `nce`, `annotation`, `mz` and linear `intensity`. UniSpec also returns the instrument. Padding and masked ions are excluded. Spline rows contain the ion index, annotation, m/z, four coefficients and eight knots. Arrow schema metadata records the model, weight hashes, format version and scale or normalization.

**Altimeter immonium masses differ from Koina's saved reference.** The package calculates the mass of each annotation independently. The [validation notes](docs/models.md) explain the difference and link every affected row.

## Development

```sh
uv venv --python 3.11
uv pip install -e '.[torch,prosit,test]'
.venv/bin/python -m pytest -m 'not models'
PEPTIDE_MODELS="$PWD/models" .venv/bin/python -m pytest
uv build --wheel
```

Dependency installation may access package indexes. With a prepopulated cache use `uv --offline`. Inference never downloads weights. Run the model tests with a local pack, or omit the environment variable to run only the contract tests.
