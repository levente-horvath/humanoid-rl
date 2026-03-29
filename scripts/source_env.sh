#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "source_env.sh must be sourced, not executed."
  echo "Use: source ${REPO_ROOT}/scripts/source_env.sh"
  exit 1
fi

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo "Missing /opt/ros/jazzy/setup.bash"
  return 1
fi

if [[ ! -f "${REPO_ROOT}/install/setup.bash" ]]; then
  echo "Missing ${REPO_ROOT}/install/setup.bash"
  echo "Build the workspace first with: colcon build --symlink-install"
  return 1
fi

set +u
source /opt/ros/jazzy/setup.bash
source "${REPO_ROOT}/install/setup.bash"

if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  source "${REPO_ROOT}/.venv/bin/activate"
fi
set -u

export HUMANOID_RL_REPO_ROOT="${REPO_ROOT}"
