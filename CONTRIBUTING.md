# Contributing to FreeGSNKE

Thank you for your interest in contributing to FreeGSNKE! We welcome bug reports, feature requests, documentation improvements, example notebooks, and pull requests.

Please note that this project is released with a [Contributor Code of Conduct](CODE_OF_CONDUCT.md). By participating in this project, you agree to abide by its terms. For security issues, please see [SECURITY.md](SECURITY.md) instead of opening a public issue.

## Development setup

1. Fork and clone the repository:
   ```shell
   git clone https://github.com/FusionComputingLab/freegsnke.git
   cd freegsnke
   ```

2. Create and activate a Python 3.10–3.14 virtual environment (e.g. using Conda/Miniforge or `venv`).

3. Install FreeGSNKE in editable mode with development dependencies:
   ```shell
   pip install -e ".[dev]"
   ```
   To also build the Sphinx documentation locally, include the `docs` extra:
   ```shell
   pip install -e ".[dev,docs]"
   ```

4. Install the [pre-commit](https://pre-commit.com/) hooks so formatting checks run automatically on commit:
   ```shell
   pre-commit install
   ```

## Code quality checks

CI enforces formatting, docstring coverage, notebook output stripping, and unit tests on every pull request targeting `main`:

- **Formatting (`black` and `isort`):**
  ```shell
  black --check freegsnke/
  isort --check --diff freegsnke/
  ```
  Run `black freegsnke/` and `isort freegsnke/` (or rely on `pre-commit`) to format modified Python files.

- **Docstring coverage (`interrogate`, minimum 95%):**
  ```shell
  interrogate --fail-under 95 freegsnke/
  ```
  Use NumPy-style docstrings and type hints for public functions, classes, and significant internal helpers.

- **Tests (`pytest`):**
  ```shell
  python -m pytest -v
  ```
  While iterating, you can run a focused test file, for example:
  ```shell
  python -m pytest -v freegsnke/tests/test_static_solver.py
  ```
  CI runs the full suite across Python 3.10, 3.12, and 3.14.

- **Jupyter notebooks (`nbstripout`):**
  Clear cell outputs from any added or modified notebooks in `examples/` before pushing; CI rejects PRs with unstripped outputs:
  ```shell
  nbstripout examples/"your_notebook.ipynb"
  ```
  Notebook execution checks run in CI once a maintainer applies the `ready-for-final-tests` label.

## Building documentation

To build the Sphinx documentation locally (see [docs/README.md](docs/README.md) for details):

```shell
cd docs
bash build_documentation.sh
```

Open `docs/_build/html/index.html` to view the generated site, or run `bash build_documentation.sh live` to serve it with live reload at `http://localhost:8000`. Do not commit generated files under `docs/_build/` or `docs/api/`.

## Opening issues

Before opening an issue:
- Confirm you are using the latest release or `main` branch.
- Search open and closed issues to check whether the problem or request has already been reported.

When opening an issue, include:
- A concise summary of the bug, question, or feature request.
- Expected behaviour versus observed behaviour.
- A minimal reproducible example (plus screenshots or plots where helpful).
- Any suspected cause or proposed fix.

## Pull requests

- Use a clear title and description explaining what changed and why.
- Reference any related issue in the description (e.g. `Closes #123`).
- Ensure `black`, `isort`, `interrogate`, `nbstripout`, and `pytest` pass locally.
- Add or update focused unit tests in `freegsnke/tests/` for bug fixes and new functionality.
- Update [README.md](README.md), `docs/`, and relevant notebooks in `examples/` if your change affects behaviour or a public API.

## Release guidance (maintainers)

PyPI publishing is automated via [`.github/workflows/publish_to_pypi.yml`](.github/workflows/publish_to_pypi.yml):

1. Update the package version in [pyproject.toml](pyproject.toml) on `main` via a reviewed PR.
2. Create and push a matching annotated or lightweight tag `v<major>.<minor>.<patch>` (for example, `v3.1.2`).
3. Verify the `Publish to PyPI` workflow succeeds and create a corresponding GitHub Release with release notes.
