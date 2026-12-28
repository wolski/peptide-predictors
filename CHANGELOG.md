# Changelog

## Unreleased

- Use four model-specific collision energies for every fitted model across the CLI, editor and Python API. Request eight explicitly in the JSON grid or with the Python `predict_splines(grid=...)` argument.

- Reuse UniSpec fragment masses and eligibility across collision energies in each spline batch. Each energy still gets its own prediction and normalization.
- Preserve zero intact b/y intensities when AlphaPeptDeep predicts only modification losses at one collision energy. Validate native channels per precursor and gather fragments by batch.

- Document the shared FASTA workflow and separate MuMDIA and Pioneer.jl integrations. Publish the guides on GitHub Pages.
- Run the FGCZ Python quality checks across the package. Add synthetic tests for model adapters and native export contracts, a Python compatibility matrix and scheduled dependency audits.
- Require PyArrow 20 or later. Earlier versions can fail when filtering arrays and writing the DIA-NN provenance metadata.
