# Contributing

Use a separate Python 3.12 environment for repository checks. Install uv and Git, then run these commands from the checkout.

```sh
export UV_PROJECT_ENVIRONMENT=.venv-check
uv sync --frozen --group docs
uv run --frozen pre-commit install --install-hooks
uv run --frozen pre-commit run --hook-stage pre-commit --all-files
uv run --frozen pre-commit run --hook-stage pre-push --all-files
```

Add unit tests in the path matching the source module, include an error case and document changes under [Unreleased](CHANGELOG.md#unreleased). Keep fixtures small and exclude model packs and generated output. For prediction changes, verify the relevant model integration tests with staged weights and networking disabled. See [development](docs/development.md) for the CI matrix, supported runtimes and coverage checks.

The build inspection and changed-line coverage scripts and the quality workflows are adapted from the [FGCZ Python project template](https://github.com/fgcz/fgcz_python_project_template/tree/0177573d19b5b742b2114162cd722e5fd2d006f5) under [Apache 2.0](LICENSES/Apache-2.0.txt). The model registry records separate terms for the prediction resources.
