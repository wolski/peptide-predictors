# Peptide Predictors

Build offline spectral libraries for MuMDIA and Pioneer.jl. Keep DIA-NN export target-only. Collision energy calibration on observed spectra, searches and rescoring belong downstream.

## Development

- Use Python 3.12 and uv for the locked environment. Follow [CONTRIBUTING.md](CONTRIBUTING.md) for both hook stages.
- Keep digestion, precursor enumeration and engine-specific modification conversion in protein-fasta. Preserve the Polars and Parquet handoff.
- Keep four collision energies as the default for all fitted models. Eight requires an explicit user grid. Accuracy studies can inform recommendations. Changing the default requires an explicit user request.
- Keep runtime imports lazy. Only explicit model installation may download weights. Update the registry hashes, adapter types, model notes and tests together.
- Mirror package modules under `tests/`. Use synthetic inputs for unit tests. Keep tests requiring staged weights under the `models` marker or the offline CPU image jobs.
- Never commit local models, generated libraries, credentials, environments or rendered documentation.
- Respect the host and storage rules of the containing workspace when running integration tests.

See [documentation guidance](docs/AGENTS.md) and [workflow guidance](.github/workflows/AGENTS.md).
