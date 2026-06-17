#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON_BIN="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON_BIN}" ]]; then
  PYTHON_BIN="$(command -v python3)"
fi
if [[ "$(uname -s)" == "Darwin" && -x "${REPO_ROOT}/.venv/bin/mjpython" ]]; then
  for arg in "$@"; do
    if [[ "${arg}" == "--render" ]]; then
      PYTHON_BIN="${REPO_ROOT}/.venv/bin/mjpython"
      PYTHON_TARGET="$(readlink "${REPO_ROOT}/.venv/bin/python" || true)"
      if [[ "${PYTHON_TARGET}" = /* ]]; then
        PYTHON_LIB_DIR="$(cd "$(dirname "${PYTHON_TARGET}")/.." && pwd)/lib"
        if [[ -f "${PYTHON_LIB_DIR}/libpython3.11.dylib" ]]; then
          export DYLD_LIBRARY_PATH="${PYTHON_LIB_DIR}${DYLD_LIBRARY_PATH:+:${DYLD_LIBRARY_PATH}}"
        fi
      fi
      break
    fi
  done
fi

export PYTHONPATH="${REPO_ROOT}/src/humanoid_rl${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON_BIN}" -m humanoid_rl.train "$@"
