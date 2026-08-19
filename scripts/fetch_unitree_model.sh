#!/usr/bin/env bash
# Fetch a Unitree robot model from MuJoCo Menagerie into the local models
# directory. The mesh assets are large binaries, so they are not committed to
# this repository; run this script once before using --robot g1.
set -euo pipefail

ROBOT="${1:-unitree_g1}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${REPO_ROOT}/src/humanoid_rl/humanoid_rl/models"
TARGET_DIR="${MODELS_DIR}/${ROBOT}"
MENAGERIE_URL="https://github.com/google-deepmind/mujoco_menagerie.git"

if [ -d "${TARGET_DIR}" ]; then
  echo "${ROBOT} already present at ${TARGET_DIR}"
  echo "Delete that directory first if you want to re-fetch it."
  exit 0
fi

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "${WORK_DIR}"' EXIT

echo "Fetching ${ROBOT} from MuJoCo Menagerie..."
git clone --filter=blob:none --sparse --depth 1 "${MENAGERIE_URL}" "${WORK_DIR}/menagerie"
git -C "${WORK_DIR}/menagerie" sparse-checkout set "${ROBOT}"

if [ ! -d "${WORK_DIR}/menagerie/${ROBOT}" ]; then
  echo "Unknown Menagerie model: ${ROBOT}" >&2
  exit 1
fi

mkdir -p "${MODELS_DIR}"
mv "${WORK_DIR}/menagerie/${ROBOT}" "${TARGET_DIR}"

echo "Installed ${ROBOT} to ${TARGET_DIR}"
echo "Model files are covered by ${TARGET_DIR}/LICENSE (Unitree Robotics, BSD-3-Clause)."
