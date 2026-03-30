#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BEST_JSON="${REPO_ROOT}/artifacts/standing_baseline/best_checkpoint.json"
SHOW_HELP=0
LAUNCH_ARGS=()

usage() {
  cat <<EOF
Usage: ./scripts/run_best_checkpoint_in_gazebo.sh [options] [-- <extra launch args>]

Launch Gazebo with the checkpoint selected in a best-checkpoint manifest.

Options:
  --best-json PATH         Path to the JSON file produced by select_best_checkpoint.sh.
                           Default: ${BEST_JSON}
  -h, --help               Show this help text.

Any arguments after '--' are forwarded to sim_with_policy.launch.py.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --best-json)
      BEST_JSON="$2"
      shift 2
      ;;
    -h|--help)
      SHOW_HELP=1
      shift
      ;;
    --)
      shift
      LAUNCH_ARGS=("$@")
      break
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ "${SHOW_HELP}" -eq 1 ]]; then
  usage
  exit 0
fi

if [[ ! -f "${BEST_JSON}" ]]; then
  echo "Best-checkpoint JSON not found: ${BEST_JSON}" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/run_sim_with_policy.sh" ]]; then
  echo "Missing executable sim helper: ${REPO_ROOT}/scripts/run_sim_with_policy.sh" >&2
  exit 1
fi

MODEL_PATH="$(
  python3 - <<'PY' "${BEST_JSON}"
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text())
model_path = payload.get("model_path")
if not model_path:
    raise SystemExit("best-checkpoint JSON is missing 'model_path'")
print(model_path)
PY
)"

if [[ ! -f "${MODEL_PATH}" ]]; then
  echo "Selected checkpoint does not exist: ${MODEL_PATH}" >&2
  exit 1
fi

echo "Launching Gazebo with best checkpoint ${MODEL_PATH}"
exec "${REPO_ROOT}/scripts/run_sim_with_policy.sh" \
  policy_mode:=learned \
  policy_model_path:="${MODEL_PATH}" \
  "${LAUNCH_ARGS[@]}"
