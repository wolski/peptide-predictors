# Predict individual peptide properties

Use the Python functions with Arrow tables or the individual CLI commands with Parquet files. For a complete search library with protein mappings and decoys, use the [FASTA workflow](getting-started.md).

## Python

The example uses DeepLC, IM2Deep, Altimeter and Prosit 2025 40PTM. Install the `torch`, `compomics` and `prosit` extras and [stage the model files](models.md) first. The call to `evaluate_intensity` uses the coefficients returned by Altimeter.

```python
import pyarrow as pa
from peptide_predictors import (
    evaluate_intensity,
    predict_im,
    predict_ms2,
    predict_rt,
    predict_splines,
)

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
at_27 = evaluate_intensity(splines, 27)
spectra = predict_ms2(precursors, model="prosit-2025-40ptm")
```

## Individual commands

For a prepared target directory, see [independent library stages](guide/stages.md). Use `--prepared` on `rt`, `im` and `ms2` to produce reusable stage directories.

These commands read a Parquet file with the same input fields. The last command requires the local UniSpec CPU export.

```sh
peptide-predictors rt precursors.parquet rt.parquet --model deeplc
peptide-predictors im precursors.parquet mobility.parquet --model im2deep
peptide-predictors splines precursors.parquet splines.parquet
peptide-predictors ms2 precursors.parquet peaks.parquet --model unispec
```

For calibrated DeepLC RT in minutes, provide a separate Arrow table of reference peptidoforms and measured `rt_minutes` via `calibration=` or a Parquet file via `--calibration`. The adapter fits the reference once per request. Without it, DeepLC returns the native PXD005573_mcp output. Do not interpret it as an observed time on your gradient.

## Input and output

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

Supply normalized collision energy in percent strictly between 0 and 100 unless the model has a narrower range. These checks do not establish accuracy across the full range. See [accepted modifications and limitations](models.md).

Output tables keep the input ID type. RT adds `rt` with its scale in schema metadata. IM adds `ccs` in Å² and `predicted_im` in V·s/cm² (1/K₀). Spectra add `annotation`, `mz`, linear `intensity` and `nce` (null for MS²PIP). Native and fitted curves store four coefficients and eight knots. Energy-independent spectra store fixed intensities. Metadata records model, version, source, weight hashes, validation status and task settings.
