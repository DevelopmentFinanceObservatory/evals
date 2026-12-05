# Contributing

Issues and pull requests are welcome. The ONE Data team maintains this repository. For a large change, open an issue first so we can agree on the approach before you write it.

Please follow the [Code of Conduct](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/CODE_OF_CONDUCT.md). Report security problems through the repository's private vulnerability reporting (Security tab, "Report a vulnerability"), and see the [security policy](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SECURITY.md). For questions, see [SUPPORT.md](https://github.com/DevelopmentFinanceObservatory/.github/blob/main/SUPPORT.md).

## Setup

You need [`just`](https://github.com/casey/just) and [`uv`](https://docs.astral.sh/uv/).

```bash
just setup   # uv sync, then uv run pre-commit install
```

## Before you open a pull request

```bash
just check    # lint, type check, test: CI's lint and test jobs
just format   # apply ruff fixes and formatting
```

CI runs `lint`, `test`, `test-lowest` and `workflow-lint` on every ready pull request, with `test` on Python 3.12 and 3.13. The `ci` job passes only when all of them pass, and it is the check the `dev` and `main` rulesets require. `just check` covers `lint`, `test` and `workflow-lint` on the Python in `.python-version` (3.12); `workflow-lint` runs actionlint in Docker and zizmor through `uvx`. CI skips draft pull requests.

`test-lowest` runs the tests against the lowest versions of the direct dependencies that `pyproject.toml` allows. To reproduce it locally:

```bash
uv run --resolution lowest-direct --all-extras --isolated pytest
```

This runs in a temporary environment on the Python in `.python-version`, as the CI job does on 3.12, and leaves `uv.lock` and `.venv` as they are. The `dev` group already holds both extras, so `--all-extras` installs the same packages the CI job does.

Pre-commit runs ruff, `ty`, codespell, actionlint, and mdformat. Ruff and `ty` settings are in `pyproject.toml`.

## Dependencies

`uv lock` takes only distributions uploaded at least three days ago (`exclude-newer` in `pyproject.toml`). To take a security fix released inside that window, add the package to `exclude-newer-package` in `[tool.uv]`, for example `exclude-newer-package = { langfuse = false }`, relock, and remove the entry once the window has passed. Dependabot opens one grouped pull request a week for Python packages and one for GitHub Actions, each version at least seven days old.

## Branches and commits

`dev` is the trunk. Branch from it and open pull requests against it. `main` is the release branch: a pull request from `dev` to `main` needs one approval and merges with a merge commit. Commit subjects follow Conventional Commits (`feat:`, `fix:`, `docs:`, `ci:`, `build:`).

## What a pull request needs

- `just check` passes, and CI is green.
- New behaviour has tests, and a bug fix has a test that fails without it.
- Docs change with the code.
- A change that needs a matching change elsewhere, such as a component suite's pinned revision or a new secret, says so in the pull request.
