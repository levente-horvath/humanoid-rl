#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ ! -f /opt/ros/jazzy/setup.bash ]]; then
  echo "ROS 2 Jazzy not found at /opt/ros/jazzy/setup.bash" >&2
  exit 1
fi

if [[ ! -f "${REPO_ROOT}/install/setup.bash" ]]; then
  echo "Workspace install setup not found. Run 'colcon build --symlink-install' first." >&2
  exit 1
fi

if [[ ! -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  echo "Project virtualenv not found at ${REPO_ROOT}/.venv. Create it before running walking baseline evaluation." >&2
  exit 1
fi

set +u
source /opt/ros/jazzy/setup.bash
source "${REPO_ROOT}/install/setup.bash"
source "${REPO_ROOT}/.venv/bin/activate"
set -u

exec "${REPO_ROOT}/.venv/bin/python" -m humanoid_rl.evaluate_walking_baseline "$@"
