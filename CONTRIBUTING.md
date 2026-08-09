# Contributing to conformalpy

Contributions are welcome! This project uses [uv](https://docs.astral.sh/uv/) for
dependency management.

## Setup

```bash
git clone https://github.com/Caparrini/conformalpy.git
cd conformalpy
uv sync --extra dev
```

## Running tests

```bash
uv run pytest
```

## Linting and formatting

```bash
uv run ruff check conformalpy tests
uv run ruff format conformalpy tests
```

CI runs both of these plus the full test matrix on every pull request.

## Documentation

Docs are built with [Quarto](https://quarto.org/) + quartodoc. If you change any
docstring in `conformalpy/`, you must regenerate and commit the API reference —
CI fails the `docs` job otherwise:

```bash
uv sync --extra docs --extra explainability
cd docs
uv run quartodoc build   # regenerates docs/reference/*.qmd — commit any changes
uv run quarto render     # optional: render the full site locally
uv run quarto preview    # optional: live preview
```

## Pull requests

Please open an issue for significant changes before submitting a PR. Keep PRs
focused and include tests for new functionality.
