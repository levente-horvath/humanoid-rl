#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${REPO_ROOT}"

echo "Checking shell scripts..."
while IFS= read -r -d '' script_path; do
  bash -n "${script_path}"
done < <(find scripts -type f -name '*.sh' -print0)

echo "Checking Python syntax..."
python3 -m py_compile \
  src/humanoid_policy/humanoid_policy/policy_node.py \
  src/humanoid_bringup/launch/inspect.launch.py \
  src/humanoid_bringup/launch/sim.launch.py \
  src/humanoid_bringup/launch/sim_with_policy.launch.py \
  src/humanoid_gazebo/launch/sim.launch.py \
  src/humanoid_rl/humanoid_rl/env.py \
  src/humanoid_rl/humanoid_rl/train.py \
  src/humanoid_rl/humanoid_rl/train_ppo.py \
  src/humanoid_rl/test/test_env.py \
  src/humanoid_bringup/scripts/send_stand_pose.py \
  src/humanoid_rl/scripts/train \
  src/humanoid_rl/scripts/train_ppo

echo "Checking package metadata..."
if rg -n 'todo@example.com|<maintainer[^>]*>TODO</maintainer>|maintainer=\"TODO\"|maintainer_email=\"todo@example.com\"' src; then
  echo "Found placeholder maintainer metadata" >&2
  exit 1
fi

if rg -n '<buildtool_depend>ament_python</buildtool_depend>' src/*/package.xml; then
  echo "Found invalid ament_python buildtool dependency" >&2
  exit 1
fi

echo "foundation_checks=ok"
