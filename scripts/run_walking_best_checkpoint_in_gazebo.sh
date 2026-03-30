#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BEST_JSON="${REPO_ROOT}/artifacts/locomotion_baseline/best_checkpoint.json"
COMMAND_X="0.15"
COMMAND_YAW="0.0"
SHOW_HELP=0
LAUNCH_ARGS=()

usage() {
  cat <<EOF
Usage: ./scripts/run_walking_best_checkpoint_in_gazebo.sh [options] [-- <extra launch args>]

Launch Gazebo with the best locomotion checkpoint and a fixed command source.

Options:
  --best-json PATH         Path to the JSON file produced by select_best_checkpoint.sh.
                           Default: ${BEST_JSON}
  --command-x X            Fixed forward command sent to /humanoid_policy/cmd_vel.
                           Default: ${COMMAND_X}
  --command-yaw Z          Fixed yaw-rate command sent to /humanoid_policy/cmd_vel.
                           Default: ${COMMAND_YAW}
  -h, --help               Show this help text.

Any arguments after '--' are forwarded to sim_with_policy.launch.py.
EOF
}

require_option_value() {
  local option_name="$1"
  if [[ $# -lt 2 || -z "${2}" ]]; then
    echo "Missing value for ${option_name}" >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --best-json)
      require_option_value "$@"
      BEST_JSON="$2"
      shift 2
      ;;
    --command-x)
      require_option_value "$@"
      COMMAND_X="$2"
      shift 2
      ;;
    --command-yaw)
      require_option_value "$@"
      COMMAND_YAW="$2"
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

echo "Launching Gazebo with best locomotion checkpoint ${BEST_JSON}"
exec "${REPO_ROOT}/scripts/run_sim_with_policy.sh" \
  policy_mode:=learned \
  policy_manifest_path:="${BEST_JSON}" \
  publish_command:=true \
  command_x:="${COMMAND_X}" \
  command_yaw:="${COMMAND_YAW}" \
  "${LAUNCH_ARGS[@]}"
