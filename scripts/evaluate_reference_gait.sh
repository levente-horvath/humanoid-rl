#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi

export PYTHONPATH="${REPO_ROOT}/src/humanoid_rl${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m humanoid_rl.evaluate_reference_gait "$@"
