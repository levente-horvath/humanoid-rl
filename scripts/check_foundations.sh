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
  src/humanoid_rl/humanoid_rl/env.py \
  src/humanoid_rl/humanoid_rl/evaluate_policy.py \
  src/humanoid_rl/humanoid_rl/evaluate_reference_gait.py \
  src/humanoid_rl/humanoid_rl/gait.py \
  src/humanoid_rl/humanoid_rl/perturbation_sweep.py \
  src/humanoid_rl/humanoid_rl/play_policy.py \
  src/humanoid_rl/humanoid_rl/policy_interface.py \
  src/humanoid_rl/humanoid_rl/train.py \
  src/humanoid_rl/humanoid_rl/train_ppo.py \
  src/humanoid_rl/humanoid_rl/g1/__init__.py \
  src/humanoid_rl/humanoid_rl/g1/env.py \
  src/humanoid_rl/humanoid_rl/g1/model.py \
  src/humanoid_rl/humanoid_rl/g1/play.py \
  src/humanoid_rl/humanoid_rl/g1/train.py \
  src/humanoid_rl/test/test_env.py \
  src/humanoid_rl/test/test_g1_walk.py \
  src/humanoid_rl/test/test_evaluate_policy.py \
  src/humanoid_rl/test/test_evaluate_reference_gait.py \
  src/humanoid_rl/test/test_gait.py \
  src/humanoid_rl/test/test_train_ppo.py

echo "Checking package metadata..."
if grep -R -n -E 'todo@example.com|<maintainer[^>]*>TODO</maintainer>|maintainer="TODO"|maintainer_email="todo@example.com"' src; then
  echo "Found placeholder maintainer metadata" >&2
  exit 1
fi

echo "research_core_checks=ok"
