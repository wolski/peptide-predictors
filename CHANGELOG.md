# Changelog

## Unreleased

- Compute the energy-independent part of Prosit 2020 HCD and Prosit 2025 40PTM once for all four energies of a library. Predictions stay bit-identical.
- Predict Altimeter libraries in several four-thread processes on Linux ARM64 and use batches of 1,000.
- **Breaking:** `library` requires `--format`. It previously wrote DIA-NN output by default.
- **Breaking:** Fix carbamidomethylation on C by default in FASTA libraries without a profile. Refuse a digest that a selected model cannot predict before opening any model. Use `--empty-fixed-mod` for unmodified cysteine.
- **Breaking:** Use Altimeter as the default MS2 model for `predict` and `config init`, as `library` already did. Presets name AlphaPeptDeep explicitly, stop at 30 residues and use NCE 35 for timsTOF.
- Keep library fragment defaults for limits that a configuration omits or sets to null. An unedited `config init` file now builds the same library as no configuration.
- List missing weights, incompatible modifications and existing outputs under `problems` in `library --dry-run` and exit with code 2.
- Reject `--nce` for models with a fixed energy. Report a missing FASTA without a traceback.
- Leave instrument settings out of prepared targets so that selections for different instruments can share RT and mobility.
- Describe every option of `rt`, `im`, `ms2`, `splines`, `predict` and `models` in the command help. Remove circular imports between library modules.

- Store one Float32 intensity per fragment and collision energy, verify aligned blocks and pack complete spectra in target m/z order. Assemble self-contained libraries by sharing immutable MS2 files where supported.
- Add `repack --lib legacy --out-lib compact` for offline conversion. Keep version 1 libraries readable. Start a fresh workspace for version 4 checkpoints and version 2 stages.
- Stream MuMDIA fragments through a single compact temporary file for mass-ordered libraries. Preserve global target counts, tie order and numerical precision.

- Set fresh FASTA library defaults to lengths 7–30, one missed cleavage, charges 1–4 and precursor m/z 300–1,800. Keep the frozen HYE profile and prepared digests unchanged. Apply predictor limits before inference.
- Allow independent, inclusive length, charge and precursor m/z limits on saved-library exports, with coverage and exclusions in the export report. Omitted limits inherit the saved window.
- Reduce MuMDIA fragment export memory by sorting compressed ranges on the destination volume and counting distinct targets globally. This requires additional temporary disk space.

- Add `prepare`, `rt --prepared`, `im --prepared`, `ms2 --prepared`, `fit` and `assemble` for independent, reusable library stages. Support replacement of individual collision energies and model-free fitting and assembly. Use a shared spectrum and fragment layout for all energies.

- Start RT, optional mobility and MS2 preparation together within one library budget. Four-energy workers consume completed blocks as they appear. Assembly waits for verified properties and fitted fragments.
- Reuse a verified protein-fasta dataset with `--digest-dir` and share identical selections and property predictions with `--shared-cache`.

- Retry transient model downloads in native CPU image builds and verify the effective batch sizes and collision-energy worker counts in the offline library tests.

- Run one process per collision energy for four-point FASTA libraries. Share target and decoy preparation, retention times, ion mobility and fragment masses. Resume an interrupted fit with `library --resume`.
- Choose FASTA batch sizes by model and task when `runtime.batch_size` is omitted or null. An integer still overrides all tasks. Standalone prediction still defaults to 128. Load the IM2Deep checkpoint once per run.

- Use four model-specific collision energies for every fitted model across the CLI, editor and Python API. Request eight explicitly in the JSON grid or with the Python `predict_splines(grid=...)` argument.

- Reuse UniSpec fragment masses and eligibility across collision energies in each spline batch. Each energy still gets its own prediction and normalization.
- Preserve zero intact b/y intensities when AlphaPeptDeep predicts only modification losses at one collision energy. Validate native channels per precursor and gather fragments by batch.

- Document the shared FASTA workflow and separate MuMDIA and Pioneer.jl integrations. Publish the guides on GitHub Pages.
- Run the FGCZ Python quality checks across the package. Add synthetic tests for model adapters and native export contracts, a Python compatibility matrix and scheduled dependency audits.
- Require PyArrow 20 or later. Earlier versions can fail when filtering arrays and writing the DIA-NN provenance metadata.
