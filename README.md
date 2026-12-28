# Peptide Predictors

**Build spectral libraries offline for MuMDIA and Pioneer.jl.** Start from a protein FASTA and use the same predictions for both search engines. Peptide Predictors handles digestion, target and decoy pairing, retention time, fragment intensities and optional ion mobility. MuMDIA reads paired Parquet tables. Pioneer.jl uses an indexed `.poin` directory that can retain the predicted collision energy curves. A targets-only export is also available for DIA-NN.

Use this workflow to choose a prediction model independently of the search engine, prepare libraries on a separate CPU host, or compare collision energies without repeating inference. Once the weights are installed, prediction runs offline on macOS with Apple silicon and on Linux x86-64 or ARM64.

[Documentation](https://wolski.github.io/peptide-predictors/) · [Getting started](docs/getting-started.md) · [MuMDIA](docs/mumdia.md) · [Pioneer.jl](docs/pioneer.md) · [Model catalogue](docs/api.md#input-and-output) · [Linux CPU image](docs/docker.md)

## Run predictions independently

Use [the staged workflow](docs/guide/stages.md) to digest once and run RT, ion mobility and MS2 independently. Each command writes Parquet files and a manifest. For sampled models, fit the collision energy curves as soon as MS2 finishes. Assemble the reusable library once the three products are ready. You can replace one energy or recalibrate RT without repeating the other predictions.

## Build for both search engines

After [setup](docs/getting-started.md), use the [CPU image](docs/docker.md) or the [pinned Pioneer.jl fork](docs/pioneer.md). For the human, yeast and E. coli example, prepare both decoy sets before prediction. Each export reads the saved predictions offline.

```sh
peptide-predictors library --fasta proteins.fasta --profile hye --format parquet \
  --prepare-for mumdia --prepare-for pioneer --out-lib saved
peptide-predictors export --lib saved --format mumdia --nce 30 --out-lib paired30
peptide-predictors export --lib saved --format pioneer --out-lib search.poin
```

[MuMDIA](docs/mumdia.md) uses the relative intensities at NCE 30. [Pioneer.jl](docs/pioneer.md) can evaluate the curves during search. Keep the complete directory for each search engine. The reusable directory can also supply [DIA-NN](docs/guide/index.md#dia-nn).

## Build for MuMDIA alone

After [setup](docs/getting-started.md), choose the digestion rules and normalized collision energy (NCE) for your experiment. This example uses trypsin, one missed cleavage and fixed carbamidomethylation of cysteine.

```sh
peptide-predictors library --fasta proteins.fasta \
  --cut 'K*,R*,!*P' --missed-cleavages 1 --min-pep-len 7 --max-pep-len 30 \
  --fixed-mod 'UniMod:4,57.021464,C' --min-pr-charge 2 --max-pr-charge 3 \
  --min-pr-mz 390 --max-pr-mz 1010 --format mumdia --nce 30 --out-lib mumdia30
```

On the search host, save the [example MuMDIA configuration](docs/mumdia-import.json) as `mumdia-import.json`. Pass both files to [MuMDIA](docs/mumdia.md#search-on-the-mumdia-host) with your mzML file. The prediction models can stay on the library host.

```sh
mumdia run --lib-precursors mumdia30/lib_precursors.parquet \
  --lib-fragments mumdia30/lib_fragments.parquet \
  --mzml sample.mzML --config mumdia-import.json --out-dir run30
```

## Change the energy without predicting again

The default FASTA workflow uses DeepLC for retention time, Altimeter for MS2 spectra and IM2Deep for ion mobility. Alongside the two MuMDIA tables, it saves a reusable Parquet directory with a curve for each retained fragment. To evaluate those curves at NCE 27, run the following command without the FASTA or model weights.

```sh
peptide-predictors export --lib mumdia30.library --format mumdia --nce 27 --out-lib mumdia27
```

Altimeter predicts the curves directly. For Prosit, AlphaPeptDeep and UniSpec, we fit cubic splines to predictions at [four energies by default](docs/guide/sampling.md). Eight energies require an explicit grid. MS²PIP HCD2021 produces a fixed spectrum. Use `--fast` for one engine and one energy when you can skip the reusable directory.

**You supply the collision energy.** Estimating it from observed spectra, searching runs and rescoring matches belong to the downstream analysis.

## Other workflows

| Goal | Where to start |
|---|---|
| Export the same predictions to several engines | [Prepare decoys and export MuMDIA, Pioneer.jl and DIA-NN libraries](docs/guide/index.md#build-once-and-change-energy-offline) |
| Configure a model, peptide filters and fragment selection | [JSON and offline editor](docs/guide/index.md) |
| Predict from a precursor table | [Python and CLI reference](docs/api.md) |
| Verify weights or check modification support | [Model sources and validation](docs/models.md) |
| Build the package or run tests | [Development](docs/development.md) |
