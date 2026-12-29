# Independent library stages

Digest once. Each predictor reads the same selected targets. RT and ion mobility can run alongside fragment prediction. Once the MS2 samples are available, you can fit the curves while the other predictors finish. Assembly joins these products into the same reusable library that [`library --format parquet`](sampling.md) writes.

## Prepare the targets

Install the package and [stage the weights](../models.md) for the three predictors. Weight installation may use the network. The commands below run offline. Only the prediction steps need the selected model runtimes and weights. For Pioneer.jl, follow the [Julia setup](../pioneer.md) before making decoys or exporting.

```sh
python -m protein_fasta.cli precursors --fasta proteins.fasta --profile mumdia \
  --min-pep-len 7 --max-pep-len 30 --missed-cleavages 1 \
  --min-pr-charge 1 --max-pr-charge 4 --min-pr-mz 300 --max-pr-mz 1800 --out digest
printf '%s\n' '{"peptides":{"max_length":30}}' > prosit.json
peptide-predictors prepare --digest-dir digest --config prosit.json \
  --ms2-model prosit-2025-40ptm --prepare-for mumdia --out prepared
```

Keep the source FASTA at the recorded path until preparation finishes. The command verifies the source, request, schema and digest files, including the producer receipt if present. It applies the configured filters and saves the ordered `targets.parquet` and the protein origin tables. You can use the same digest with several configurations. Select compatible lengths, charges, instruments and modifications for each group. Repeat `--prepare-for` to request more decoy sets.

## Run three independent predictions

```sh
peptide-predictors rt prepared rt --prepared --model deeplc
peptide-predictors im prepared im --prepared --model im2deep
peptide-predictors ms2 prepared ms2 --prepared --model prosit-2025-40ptm
```

Each line can be a separate scheduler job with the same read-only input. When you change the MS2 model, the command resolves its default fragment charges and energy grid again. Explicit settings still need to be compatible with the new model. The commands use model-specific [batch sizes and thread limits](threads.md). Give the scheduler an aggregate CPU and memory budget for all concurrent jobs. Use `library` if you want one command to manage admission and cleanup. Without `--prepared`, the [single-file commands](../api.md#individual-commands) still read and write individual Parquet files.

| Command | Product | Key and meaning |
| --- | --- | --- |
| `rt` | `rt.parquet` | One `rt` per target `id`. Read the scale from `stage.json`. DeepLC accepts `--calibration`. |
| `im` | `im.parquet` | One CCS in Å² and `predicted_im` in V·s/cm² per target `id`. Omit this job when IM is disabled in the configuration. |
| `ms2` | `pairs.parquet` | Each row has its own `id`, a target `pair`, a role and the `spectrum_id` of its unique peptide and charge. Decoys inherit the target properties. |
| Sampled MS2 | `block-*/fragments.parquet` and `ce-*/intensities.parquet` | The layout stores annotation and m/z once. Each worker writes an intensity per `(spectrum_id, fragment_id)`. The fragment index starts at zero for each spectrum. |
| Native or fixed MS2, or `fit` | `predicted.parquet` | The reusable fragment schema calls the same local index `source_order`. Each peak carries four spline coefficients or a fixed intensity. |

Each prediction directory has a versioned `stage.json` with checksums, selection identity and timing. The file appears last. Read the `*.progress.json` files for live counts. Keep the products immutable and copy whole directories when moving them. On the same filesystem, stages can share files through hard links.

## Fit, assemble and export

```sh
peptide-predictors fit --ms2 ms2 --out fitted
peptide-predictors assemble --prepared prepared --rt rt --im im --ms2 fitted --out-lib library
peptide-predictors export --lib library --format mumdia --nce 30 --out-lib mumdia30
```

For Prosit, AlphaPeptDeep and UniSpec, each worker loads one model and processes successive batches at one energy. Four energies are the default. The [sampling grid](sampling.md) comes from the model or an explicit configuration. Fit verifies the layout, sample checksums, NCE and row identities before fitting complete spectra in grid order. With native Altimeter, MS²PIP or a fixed-energy configuration, skip `fit` and pass `--ms2 ms2` to assembly. Omit `--im` only for a configuration with IM disabled.

Assembly verifies target identity, the property joins and fragment coverage. It publishes the library after validation. The two MuMDIA files are `mumdia30/lib_precursors.parquet` and `mumdia30/lib_fragments.parquet`. Other [exports](index.md) can read the same library.

## Change one prediction

To replace Prosit NCE 28 with 29, keep the original layout and the other three samples.

```sh
peptide-predictors ms2 prepared ce29 --prepared --layout ms2 --nce 29 --replace-nce 28
peptide-predictors fit --ms2 ms2 --sample ce29 --out fitted29
peptide-predictors assemble --prepared prepared --rt rt --im im --ms2 fitted29 --out-lib library29
```

To repair the original NCE 28, pass `--nce 28` alone with `--layout ms2`. A replacement inherits the original model, batch boundaries and worker width. Use another `--sample` for each additional replacement. The grid must remain strictly increasing and span 20 to 41. To evaluate an existing fitted curve at another NCE, run only `export`.

| Change or interruption | What to run |
| --- | --- |
| New RT model or calibration, or a new IM model | Rerun that property, then assemble and export. Use a fresh destination for each changed product. |
| Interrupted MS2 with a sealed checkpoint | Repeat the same MS2 command with `--resume`. Verified completed energies are reused. |
| New MS2 model compatible with the same targets | Run MS2 and any required fit, then assemble and export with the existing properties. |
| New FASTA, digestion, chemistry or wider target selection | Regenerate the digest if its inputs changed. Prepare the selection again and regenerate the affected predictions. |
| Narrower [precursor bounds](index.md#predict-broadly-and-export-a-subset), different fragment ranking, threshold or export energy | Repeat `export` on the saved library within its supported range. |

An incomplete directory without a stage receipt cannot be assembled. For interrupted steps other than MS2, use a fresh destination. Successful staged builds keep their intermediates. The single-command workflow still cleans its private workspace.
