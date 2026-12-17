#!/usr/bin/env bash

set -euo pipefail

# ==========================================================
# Configuration
# ==========================================================

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Default virtual environment location
VENV_DIR="${EARTHML_VENV:-$ROOT_DIR/../.venv}"

export UV_PROJECT_ENVIRONMENT="$VENV_DIR"

# ==========================================================
# Tests
# ==========================================================

cd "$ROOT_DIR"

echo "Repository:  $ROOT_DIR"
echo "Environment: $VENV_DIR"
echo

exec uv run --group test python -m pytest "$@"
# exec uv run --no-sync python -m pytest "$@"
