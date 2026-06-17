#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/scripts/source_env.sh"

echo "repo_root=${HUMANOID_RL_REPO_ROOT}"
echo "python=$(command -v python3)"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "virtualenv=${VIRTUAL_ENV}"
else
  echo "virtualenv=not-activated"
fi

python3 - <<'PY'
import importlib.util
modules = ["numpy", "gymnasium", "mujoco", "stable_baselines3", "torch"]
missing = [name for name in modules if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing Python modules: {', '.join(missing)}")
print("python_modules_ok=" + ",".join(modules))
PY

echo "research_core_verification=ok"
