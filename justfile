# dfo-evals developer commands
# Run 'just' or 'just --list' to see all available targets.

# Show available commands (default)
_default:
    @just --list --unsorted

# First-time setup: sync dependencies and install pre-commit hooks
setup: sync
    uv run pre-commit install

# Install the package and dev dependencies into .venv
sync:
    uv sync

# Lint and format check, without fixes
lint:
    uv run ruff check .
    uv run ruff format --check .

# Apply ruff fixes and formatting
format:
    uv run ruff check --fix .
    uv run ruff format .

# Type check with ty (settings in pyproject.toml)
typecheck:
    uv run ty check

# Run the test suite
test:
    uv run pytest

# actionlint and zizmor over .github, at the versions ci.yml pins. Needs Docker
workflow-lint:
    docker run --rm --volume "$PWD:/repo" --workdir /repo rhysd/actionlint:1.7.12@sha256:b1934ee5f1c509618f2508e6eb47ee0d3520686341fec936f3b79331f9315667 -color
    uvx zizmor==1.33.1 --offline .github

# Everything CI's lint, test and workflow-lint jobs run. Green predicts green
check: lint typecheck test workflow-lint
