#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${REPO_ROOT}/artifacts/locomotion_baseline_long"
TOTAL_TIMESTEPS=1000000
CHECKPOINT_INTERVAL=50000
TRAIN_EVAL_EPISODES=20
SELECT_EPISODES=20
ROLLOUT_STEPS=256
SEED=0
SELECT_SAMPLE_COMMAND=1
SHOW_HELP=0
LAUNCH_ARGS=()

usage() {
  cat <<EOF
Usage: ./scripts/train_select_and_run_best_checkpoint.sh [options] [-- <extra launch args>]

Train a longer locomotion baseline, rank the saved checkpoints, and launch the
best checkpoint in Gazebo.

Options:
  --run-root PATH          Output directory for training artifacts.
                           Default: ${RUN_ROOT}
  --total-timesteps N      Total PPO training timesteps.
                           Default: ${TOTAL_TIMESTEPS}
  --checkpoint-interval N  Timesteps between saved checkpoints.
                           Default: ${CHECKPOINT_INTERVAL}
  --train-eval-episodes N  Episodes for the training script's final evaluation.
                           Default: ${TRAIN_EVAL_EPISODES}
  --select-episodes N      Episodes per checkpoint during best-checkpoint selection.
                           Default: ${SELECT_EPISODES}
  --select-sample-command  Rank checkpoints using sampled locomotion commands.
                           Default: enabled
  --no-select-sample-command
                           Rank checkpoints using the fixed zero command instead.
  --rollout-steps N        Deterministic rollout steps after training.
                           Default: ${ROLLOUT_STEPS}
  --seed N                 Random seed used for training and selection.
                           Default: ${SEED}
  -h, --help               Show this help text.

Any arguments after '--' are forwarded to run_best_checkpoint_in_gazebo.sh.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      RUN_ROOT="$2"
      shift 2
      ;;
    --total-timesteps)
      TOTAL_TIMESTEPS="$2"
      shift 2
      ;;
    --checkpoint-interval)
      CHECKPOINT_INTERVAL="$2"
      shift 2
      ;;
    --train-eval-episodes)
      TRAIN_EVAL_EPISODES="$2"
      shift 2
      ;;
    --select-episodes)
      SELECT_EPISODES="$2"
      shift 2
      ;;
    --select-sample-command)
      SELECT_SAMPLE_COMMAND=1
      shift
      ;;
    --no-select-sample-command)
      SELECT_SAMPLE_COMMAND=0
      shift
      ;;
    --rollout-steps)
      ROLLOUT_STEPS="$2"
      shift 2
      ;;
    --seed)
      SEED="$2"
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

if [[ ! -x "${REPO_ROOT}/scripts/train_locomotion_baseline.sh" ]]; then
  echo "Missing executable training helper: ${REPO_ROOT}/scripts/train_locomotion_baseline.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/select_best_checkpoint.sh" ]]; then
  echo "Missing executable checkpoint selector: ${REPO_ROOT}/scripts/select_best_checkpoint.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/run_best_checkpoint_in_gazebo.sh" ]]; then
  echo "Missing executable Gazebo launcher: ${REPO_ROOT}/scripts/run_best_checkpoint_in_gazebo.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/plot_training_run.sh" ]]; then
  echo "Missing executable training plotter: ${REPO_ROOT}/scripts/plot_training_run.sh" >&2
  exit 1
fi

mkdir -p "${RUN_ROOT}"

echo "Training locomotion baseline into ${RUN_ROOT}"
"${REPO_ROOT}/scripts/train_locomotion_baseline.sh" \
  --run-root "${RUN_ROOT}" \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --rollout-steps "${ROLLOUT_STEPS}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --eval-episodes "${TRAIN_EVAL_EPISODES}" \
  --seed "${SEED}"

echo "Selecting best checkpoint from ${RUN_ROOT}/checkpoints"
SELECT_CMD=(
  "${REPO_ROOT}/scripts/select_best_checkpoint.sh"
  --checkpoint-dir "${RUN_ROOT}/checkpoints"
  --episodes "${SELECT_EPISODES}"
  --seed "${SEED}"
  --best-json "${RUN_ROOT}/best_checkpoint.json"
  --ranking-json "${RUN_ROOT}/checkpoint_rankings.json"
)
if [[ "${SELECT_SAMPLE_COMMAND}" -eq 1 ]]; then
  SELECT_CMD+=(--sample-command)
fi
"${SELECT_CMD[@]}"

echo "Generating plots in ${RUN_ROOT}/plots"
"${REPO_ROOT}/scripts/plot_training_run.sh" \
  --run-root "${RUN_ROOT}"

echo "Launching best checkpoint from ${RUN_ROOT}/best_checkpoint.json"
exec "${REPO_ROOT}/scripts/run_best_checkpoint_in_gazebo.sh" \
  --best-json "${RUN_ROOT}/best_checkpoint.json" \
  -- \
  "${LAUNCH_ARGS[@]}"
