# Documentation

Keep the examples consistent with CLI help and test them with the synthetic FASTA. Explain which steps require network access, staged weights or Julia. Use relative links inside the site. Add new pages to the navigation in [mkdocs.yml](../mkdocs.yml).

Run `uv run --frozen --group docs mkdocs build --strict`. Publish the generated site through the [Pages workflow](../.github/workflows/pages.yml).
