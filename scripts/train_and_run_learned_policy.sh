#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_OUT="${REPO_ROOT}/artifacts/ppo_humanoid_stand"
TOTAL_TIMESTEPS=2048
ROLLOUT_STEPS=64
SEED=0
COMMAND_X=0.0
COMMAND_YAW=0.0
SAMPLE_COMMAND=0
FORCE_TRAIN=0
SHOW_HELP=0
LAUNCH_ARGS=()

usage() {
  cat <<EOF
Usage: ./scripts/train_and_run_learned_policy.sh [options] [-- <extra launch args>]

Train a PPO checkpoint if needed, then launch Gazebo with the learned policy.

Options:
  --model-out PATH         Checkpoint path prefix without the .zip suffix.
                           Default: ${MODEL_OUT}
  --total-timesteps N      PPO training timesteps if training is needed.
                           Default: ${TOTAL_TIMESTEPS}
  --rollout-steps N        PPO post-train eval rollout steps.
                           Default: ${ROLLOUT_STEPS}
  --seed N                 PPO seed. Default: ${SEED}
  --command-x VALUE        Fixed forward command for training. Default: ${COMMAND_X}
  --command-yaw VALUE      Fixed yaw-rate command for training. Default: ${COMMAND_YAW}
  --sample-command         Train with randomized reset commands.
  --force-train            Retrain even if the checkpoint already exists.
  -h, --help               Show this help text.

Any arguments after '--' are forwarded to sim_with_policy.launch.py.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-out)
      MODEL_OUT="$2"
      shift 2
      ;;
    --total-timesteps)
      TOTAL_TIMESTEPS="$2"
      shift 2
      ;;
    --rollout-steps)
      ROLLOUT_STEPS="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
      shift 2
      ;;
    --command-x)
      COMMAND_X="$2"
      shift 2
      ;;
    --command-yaw)
      COMMAND_YAW="$2"
      shift 2
      ;;
    --sample-command)
      SAMPLE_COMMAND=1
      shift
      ;;
    --force-train)
      FORCE_TRAIN=1
      shift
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

if [[ ! -x "${REPO_ROOT}/scripts/run_phase3_ppo.sh" ]]; then
  echo "Missing executable PPO helper: ${REPO_ROOT}/scripts/run_phase3_ppo.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/run_sim_with_policy.sh" ]]; then
  echo "Missing executable sim helper: ${REPO_ROOT}/scripts/run_sim_with_policy.sh" >&2
  exit 1
fi

MODEL_ZIP="${MODEL_OUT}.zip"

if [[ "${FORCE_TRAIN}" -eq 1 || ! -f "${MODEL_ZIP}" ]]; then
  TRAIN_ARGS=(
    --total-timesteps "${TOTAL_TIMESTEPS}"
    --rollout-steps "${ROLLOUT_STEPS}"
    --seed "${SEED}"
    --model-out "${MODEL_OUT}"
    --command-x "${COMMAND_X}"
    --command-yaw "${COMMAND_YAW}"
  )
  if [[ "${SAMPLE_COMMAND}" -eq 1 ]]; then
    TRAIN_ARGS+=(--sample-command)
  fi

  echo "Training PPO checkpoint at ${MODEL_ZIP}"
  "${REPO_ROOT}/scripts/run_phase3_ppo.sh" "${TRAIN_ARGS[@]}"
else
  echo "Using existing PPO checkpoint at ${MODEL_ZIP}"
fi

echo "Launching Gazebo with learned policy ${MODEL_ZIP}"
exec "${REPO_ROOT}/scripts/run_sim_with_policy.sh" \
  policy_mode:=learned \
  policy_model_path:="${MODEL_ZIP}" \
  "${LAUNCH_ARGS[@]}"
