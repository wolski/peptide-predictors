# Peptide Predictors

**Prepare spectral libraries for MuMDIA and Pioneer.jl from one protein FASTA.** Choose your prediction models, prepare both decoy sets and save the predictions once. Export paired tables for MuMDIA or an indexed library for Pioneer.jl. This lets a lab build libraries on a CPU server and search the resulting files on a different machine.

[Build your first library](getting-started.md) · [Use it in MuMDIA](mumdia.md) · [Use it in Pioneer.jl](pioneer.md)

## Where the library fits

| Stage | Responsibility | Result |
|---|---|---|
| Digest the FASTA | [protein-fasta](https://github.com/anndata-omics-bridge/protein-fasta) applies cleavage rules, localized modifications, charge and mass limits | Precursors linked to their source proteins |
| Predict properties | Peptide Predictors runs the selected models locally and predicts fragment spectra separately for targets and paired decoys | Reusable Parquet tables and a manifest recording model versions, hashes and settings |
| Export for a search | Peptide Predictors selects peaks and writes curves for Pioneer.jl or intensities at your NCE for MuMDIA | An engine-specific spectral library |
| Analyze observed data | MuMDIA or Pioneer.jl imports its native library, processes the DIA data and scores matches | Identifications and quantities |

## Reusing predictions at another collision energy

Suppose a laboratory wants to compare NCE 27 with NCE 30 while keeping the FASTA, predictor and precursor settings fixed. Export two pairs of tables from one saved library. Each export evaluates the stored curves and selects fragments at the requested energy. The top fragments can differ between exports.

These curves describe how a model predicts fragment intensity as energy changes. They cannot tell you which energy best matches an acquisition. Experimental CE calibration and rescoring remain downstream tasks. The [sampling study](guide/sampling.md) measures how well fitted curves reproduce direct predictions at held-out energies. It makes no claim about identification rates.

## Choose an output

| Destination | Files | Decoys |
|---|---|---|
| [MuMDIA](mumdia.md) | Precursor and fragment Parquet tables | Paired targets and decoys with separate predicted spectra |
| [Pioneer.jl](pioneer.md) | Indexed `.poin` directory with curves or fixed spectra | Paired targets and decoys using the pinned Pioneer fork |
| [DIA-NN](guide/index.md#dia-nn) | One `.speclib.parquet` file | Targets only, with decoys handled by DIA-NN |

To share predictions across engines, [prepare each required decoy set](guide/index.md#build-once-and-change-energy-offline) when building the library. Export from the saved directory without loading the models. For individual retention, mobility or spectrum predictions, use the [Arrow API or Parquet CLI](api.md).
