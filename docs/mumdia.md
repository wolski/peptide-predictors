# Use Peptide Predictors with MuMDIA

MuMDIA can accept a prepared library through its existing [two-file input](https://github.com/CompOmics/MuMDIA/blob/17143ee2dee9ebdd61f4a7fd86a559dab7066bf7/README.md#quickstart). That makes it possible to move FASTA digestion, peptidoform enumeration and prediction out of a MuMDIA search without changing the engine or installing a prediction service.

## Suggested integration for MuMDIA

Offer Peptide Predictors as an optional library builder beside the existing FASTA workflow. Run it once per database and prediction configuration, then pass the exported file paths to each search. This gives MuMDIA users access to Altimeter, Prosit, UniSpec and other [supported models](api.md#input-and-output) without maintaining an adapter for each one in the search engine.

The two programs can run on different machines. Only the library host needs the prediction models. The search host needs MuMDIA, the two exported files, the experimental data and any dependencies of the chosen search and rescoring methods. No DIA-NN conversion step is required.

## Build on the library host

After [installing the models](getting-started.md#install-on-the-library-host), put your protein database in `proteins.fasta`. Choose cleavage rules, modification sites, charge range and mass windows for your experiment. This example uses trypsin with one missed cleavage and a normalized collision energy (NCE) of 30.

```sh
peptide-predictors library --fasta proteins.fasta \
  --cut 'K*,R*,!*P' --missed-cleavages 1 --min-pep-len 7 --max-pep-len 30 \
  --fixed-mod 'UniMod:4,57.021464,C' --min-pr-charge 2 --max-pr-charge 3 \
  --min-pr-mz 390 --max-pr-mz 1010 --format mumdia --nce 30 --out-lib mumdia30
```

The [FASTA producer](https://github.com/anndata-omics-bridge/protein-fasta) accepts a subset of [DIA-NN digestion options](https://github.com/vdemichev/DiaNN#command-line-reference). Repeat `--fasta` to combine databases. For optional methionine oxidation, add `--var-mod 'UniMod:35,15.994915,M' --var-mods 1`. Use `--dry-run` to review the precursor count and model choices first.

| Artifact | Purpose |
|---|---|
| `mumdia30/lib_precursors.parquet` | Target and decoy identities, protein mappings, charge, precursor m/z, predicted retention and optional inverse mobility |
| `mumdia30/lib_fragments.parquet` | Fragment m/z, intensity, annotation and cardinality, linked by candidate ID |
| `mumdia30/manifest.json` | Input provenance, settings, models, weight digests and counts for the export |
| `mumdia30.library/` | Reusable predictions for subsequent exports. Keep this on the library host |

The writer predicts separate spectra for targets and decoys and retains complete pairs. See [pair construction and exclusions](guide/index.md#mumdia). The reusable directory can be much larger than the two search inputs. Use `--fast` when you need just the current export.

## Search on the MuMDIA host

Transfer the exported pair together and keep the manifest for provenance. Prepare a **MuMDIA** configuration separately from the prediction JSON. Save [this minimal example](mumdia-import.json) as `mumdia-import.json` or merge the three fields into the existing `rt_im_train` block. Leave predictor interpreter paths unset.

```json
{
  "rt_im_train": {
    "library_irt": "library",
    "multihead_calibration": 0,
    "finetune_deeplc": false
  }
}
```

These settings retain the supplied retention predictions. MuMDIA still aligns the library to observations in each run. Keep the search, rescoring and quantification settings appropriate for the experiment. Inspect [MuMDIA's configuration reference](https://github.com/CompOmics/MuMDIA/blob/17143ee2dee9ebdd61f4a7fd86a559dab7066bf7/docs/24_config_reference.md) when updating the engine.

```sh
mumdia doctor --config mumdia-import.json
mumdia run --lib-precursors mumdia30/lib_precursors.parquet \
  --lib-fragments mumdia30/lib_fragments.parquet \
  --mzml sample.mzML --config mumdia-import.json --out-dir run30
```

Supply the two library flags in place of `--fasta`. Choose a fresh run directory. In [MuMDIA's run manifest](https://github.com/CompOmics/MuMDIA/blob/17143ee2dee9ebdd61f4a7fd86a559dab7066bf7/rust/mumdia/crates/mumdia/src/stages/run.rs#L1072-L1112), check that both `model_identities.rt_predictor` and `model_identities.fragment_predictor` equal `imported-library`. This confirms which predictions reached the search.

## Reuse or rebuild

| What changed? | Action |
|---|---|
| Another compatible mzML run | Reuse the same two exported tables |
| Different NCE or fragment selection | Export from the saved library if the stored intensities support the new setting |
| Different FASTA, digestion, modifications, precursor range or prediction model | Build a new library |

For example, return to the library host to export a second pair at NCE 27.

```sh
peptide-predictors export --lib mumdia30.library --format mumdia --nce 27 --out-lib mumdia27
```

MuMDIA receives one intensity per fragment. Peptide Predictors evaluates curves at the requested NCE and reapplies fragment selection. It never estimates the best NCE from observed data. Choosing or calibrating that setting belongs to the search workflow.

## Compatibility check

The [builder image at 3d453d0](https://github.com/wolski/peptide-predictors/tree/3d453d04d6777224ed4aac9699114d1a9741525e) ran offline on Linux x86-64 using the [two synthetic proteins](getting-started.md#check-the-digest) from the quickstart. The explicit example allows one missed cleavage, while the [HYE quickstart](getting-started.md#build-and-export) allows zero.

| Digest | MS2 model | NCE | Targets | Decoys | Fragment rows per export |
|---|---|---|---:|---:|---:|
| Explicit | Altimeter | 30 and 27 | 14 | 14 | 331 |
| HYE | Altimeter | 30 and 27 | 9 | 9 | 211 |
| HYE | Prosit 2025 40PTM | 30 | 9 | 9 | 206 |

With the explicit digest, the two Altimeter exports had byte-identical precursor tables. Of the 331 fragments per export, 305 shared the same candidate ID and fragment annotation across energies. Intensities changed for 284 of those shared fragments.

On macOS arm64, the [MuMDIA 0.22.0 library reader](https://github.com/CompOmics/MuMDIA/blob/17143ee2dee9ebdd61f4a7fd86a559dab7066bf7/rust/mumdia/crates/mumdia/src/index.rs#L1812-L1833) and [seed search index](https://github.com/CompOmics/MuMDIA/blob/17143ee2dee9ebdd61f4a7fd86a559dab7066bf7/rust/mumdia/crates/mumdia/src/stages/search_seed.rs#L164-L223) loaded and indexed all five exports. `mumdia doctor` accepted the configuration above. This check covers file compatibility and indexing only. It does not measure identification sensitivity, false discovery rates or quantitative accuracy.
