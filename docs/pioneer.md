# Prepare a library for Pioneer.jl

Pioneer.jl can evaluate a fragment's intensity at different normalized collision energies during a search. Keep the curves in the indexed `.poin` library to use that capability. A fixed spectrum is also supported.

## Build for Pioneer.jl alone

Use the [CPU image](docker.md), which includes Julia and the pinned Pioneer.jl fork. For a native installation, follow the [Julia 1.12.5 setup](guide/index.md#pioneer) on the library host. Use the [same revision](https://github.com/wolski/Pioneer.jl/tree/cd89324bd14d385fbc7279dab8d732f6ade8c8a8) and Julia version on the search host. This is the fork tested by the writer.

With the [example FASTA and model weights](getting-started.md), run the following command in the configured environment.

```sh
peptide-predictors library --fasta proteins.fasta --profile hye \
  --format pioneer --out-lib search.poin
```

The CLI calls Julia locally to shuffle decoys, index the library and reopen the main and presearch indexes. It checks one peak at NCE 23, 30 and 35 after reloading a spline library. Transfer the entire `search.poin` directory to the search host and use it as the library in Pioneer.jl. Keep `search.poin.library` on the prediction host for future exports.

## Share predictions with MuMDIA

Each engine pairs decoys differently. Request both sets before predicting so that both exports include their own partners. Identical peptide and charge combinations share MS2 predictions. Use a new output path for every export.

```sh
peptide-predictors library --fasta proteins.fasta --profile hye --format parquet \
  --prepare-for mumdia --prepare-for pioneer --out-lib saved
peptide-predictors export --lib saved --format pioneer --out-lib shared.poin
peptide-predictors export --lib saved --format mumdia --nce 30 --out-lib paired30
```

The [MuMDIA export](mumdia.md) selects peaks at the requested NCE. Pioneer.jl ranks curves by area by default. The CLI also supports [ranking at a reference energy](guide/index.md#pioneer). Neither export needs the model weights. Pioneer.jl export still requires the Julia environment.

## Choose a representation

- **Native curves** come from Altimeter, the default MS2 predictor.
- **Fitted curves** use the same cubic basis for other energy-dependent models. See the [sampling study](guide/sampling.md) for the fit error.
- **Fixed spectra** come from MS²PIP HCD2021 or a single-energy build. Add `--fast --nce 30` to the Pioneer.jl-only build for one energy without a reusable directory.

Use fully specific digestion. Check the [encoding limits](guide/index.md#pioneer) before changing charge, peptide length or fragment count. Collision energy calibration against experimental spectra and rescoring belong to the downstream search workflow.
