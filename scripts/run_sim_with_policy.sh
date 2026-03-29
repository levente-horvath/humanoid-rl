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

set +u
source /opt/ros/jazzy/setup.bash
source "${REPO_ROOT}/install/setup.bash"

if [[ -f "${REPO_ROOT}/.venv/bin/activate" ]]; then
  source "${REPO_ROOT}/.venv/bin/activate"
fi
set -u

exec ros2 launch humanoid_bringup sim_with_policy.launch.py "$@"
