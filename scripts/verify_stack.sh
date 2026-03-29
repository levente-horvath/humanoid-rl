#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

source "${REPO_ROOT}/scripts/source_env.sh"

require_cmd() {
  local command_name="$1"
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "Missing required command: ${command_name}" >&2
    exit 1
  fi
}

require_cmd ros2
require_cmd colcon

echo "repo_root=${HUMANOID_RL_REPO_ROOT}"
echo "ros2=$(command -v ros2)"
echo "colcon=$(command -v colcon)"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  echo "virtualenv=${VIRTUAL_ENV}"
else
  echo "virtualenv=not-activated"
fi

ros2 pkg prefix humanoid_bringup >/dev/null
ros2 pkg prefix humanoid_policy >/dev/null
ros2 pkg prefix humanoid_rl >/dev/null

ros2 pkg executables humanoid_policy | rg '^humanoid_policy '
ros2 pkg executables humanoid_rl | rg '^humanoid_rl '

python3 - <<'PY'
import importlib.util
modules = ["numpy", "gymnasium", "mujoco"]
missing = [name for name in modules if importlib.util.find_spec(name) is None]
if missing:
    raise SystemExit(f"Missing Python modules: {', '.join(missing)}")
print("python_modules_ok=" + ",".join(modules))
PY

echo "stack_verification=ok"
