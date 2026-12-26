# Development

The [FGCZ Python template](https://github.com/fgcz/fgcz_python_project_template) provides the conventions for uv builds, Cyclopts, Loguru, strict Pyright, Ruff, deptry, pytest, pre-commit and MkDocs. The combined AlphaPeptDeep and TensorFlow lock targets Python 3.12. Keep the development environment separate from the installation containing all model extras.

```sh
export UV_PROJECT_ENVIRONMENT=.venv-check
uv sync --frozen --group docs --python 3.12
uv run --frozen pre-commit run --all-files
uv run --frozen pre-commit run --hook-stage pre-push --all-files
```

With a populated cache, set `UV_OFFLINE=1`. Use `uv run --frozen pre-commit install --install-hooks` to enable both hook stages in a checkout. The [browser test](https://github.com/wolski/peptide-predictors/blob/main/tests/editor.cjs) uses a locally installed Playwright and Chromium only in development. Pass a generated HTML path and an empty scratch directory to `node tests/editor.cjs`. No Node.js installation is required by the editor itself.

## What CI checks

The [quality workflow](https://github.com/wolski/peptide-predictors/actions/workflows/ci.yml) runs both hook stages. Ruff checks style and formatting. Strict Pyright checks the package, tests and scripts. The [adapter stubs](https://github.com/wolski/peptide-predictors/tree/main/typings) describe optional model dependencies. Partial Arrow and NumPy signatures require scoped exceptions. The tests can access private helpers. Deptry checks the declared dependencies. The FGCZ test layout checker is installed from a pinned template revision.

The offline suite uses synthetic inputs and substitutes the model and Julia calls. It requires 100% line and branch coverage across the Python package and 100% changed-line coverage. The default comparison is local `main`. Set `DIFF_COVER_BASE` to compare with another commit. The distribution check builds a source archive and wheel, then inspects the wheel for the CLI entry point, type marker, model registry, Julia writer and editor assets.

CI also installs the base package with its `test` extra. It resolves the oldest direct dependencies on Python 3.12 and the latest compatible dependencies on Python 3.14. The AlphaPeptDeep input test uses a real pandas DataFrame and a substitute model. This matrix tests the Python interface and file contracts. It does not establish compatibility of all optional model runtimes with Python 3.14.

The [CPU image workflow](https://github.com/wolski/peptide-predictors/actions/workflows/docker.yml) builds on Linux x86-64 and ARM64. After staging weights, it runs the synthetic FASTA and reuse tests with networking disabled. These include MuMDIA paired Parquet export and Pioneer.jl indexing and reload. Only successful main builds publish the combined image.

The [security workflow](https://github.com/wolski/peptide-predictors/actions/workflows/security.yml) audits the locked development environment weekly and on demand. Run it locally with `uv run --frozen pre-commit run dependency-audit --hook-stage manual --all-files`. It requires a network connection. Packages installed directly from Git may lack a published advisory record.

## Build the documentation

```sh
uv run --frozen --group docs mkdocs build --strict
uv run --frozen --group docs mkdocs serve
```

The [MkDocs configuration](https://github.com/wolski/peptide-predictors/blob/main/mkdocs.yml) reads the documentation under `docs/` and writes the static site to `public/`. The documentation build requires no model weights.

## Verification

The [offline length-sorting benchmark](https://github.com/wolski/peptide-predictors/blob/main/benchmarks/README.md) compares end-to-end prediction times and output agreement across all 25 model and task combinations on an Apple M4 Pro. Its shared cohort covers lengths 7–30. The [long-peptide check](models.md#length-sorting) also exercises the 40- and 50-residue padding groups in Prosit 2026.

Run `.venv-check/bin/python -m pytest -m 'not models'` for input and registry checks. For the full suite, use the [offline Mac procedure](models.md#offline-mac-check). The shared Prosit 2024 and 22-PTM iRT checkpoint has one explicit expected failure against the original 10⁻⁶ threshold. Altimeter computes each immonium mass independently of earlier annotations, which changes 51 values in the public fixture.
