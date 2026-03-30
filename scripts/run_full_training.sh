#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${REPO_ROOT}/artifacts/full_training_run"
TOTAL_TIMESTEPS=200000
ROLLOUT_STEPS=512
CHECKPOINT_INTERVAL=10000
EVAL_EPISODES=10
SELECT_EPISODES=10
SWEEP_EPISODES=10
SEED=0
RUN_VERIFY=1
RUN_TESTS=1
RUN_PLOTS=1
SHOW_HELP=0
FORWARD_ARGS=()

usage() {
  cat <<EOF
Usage: ./scripts/run_full_training.sh [options]

Run the recommended end-to-end locomotion workflow:
  1. verify the ROS 2 + MuJoCo stack
  2. run the focused RL test suite
  3. train the locomotion baseline
  4. plot the resulting run artifacts

Options:
  --run-root PATH          Output directory for the full training run.
                           Default: ${RUN_ROOT}
  --total-timesteps N      Total PPO training timesteps. Default: ${TOTAL_TIMESTEPS}
  --rollout-steps N        Deterministic rollout steps after training. Default: ${ROLLOUT_STEPS}
  --checkpoint-interval N  Timesteps between saved checkpoints. Default: ${CHECKPOINT_INTERVAL}
  --eval-episodes N        Episodes for final checkpoint evaluation. Default: ${EVAL_EPISODES}
  --select-episodes N      Episodes per saved checkpoint during ranking.
                           Default: ${SELECT_EPISODES}
  --sweep-episodes N       Episodes per command during the walking sweep.
                           Default: ${SWEEP_EPISODES}
  --seed N                 Random seed. Default: ${SEED}
  --skip-verify            Skip scripts/verify_stack.sh.
  --skip-tests             Skip the focused pytest suite.
  --skip-plots             Skip scripts/plot_training_run.sh.
  -h, --help               Show this help text.

Any unsupported arguments are forwarded to train_locomotion_baseline.sh so options
such as --skip-smoke, --smoke-steps, --sample-command, or curriculum settings can
still be controlled from this wrapper.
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
    --run-root)
      require_option_value "$@"
      RUN_ROOT="$2"
      shift 2
      ;;
    --total-timesteps)
      require_option_value "$@"
      TOTAL_TIMESTEPS="$2"
      shift 2
      ;;
    --rollout-steps)
      require_option_value "$@"
      ROLLOUT_STEPS="$2"
      shift 2
      ;;
    --checkpoint-interval)
      require_option_value "$@"
      CHECKPOINT_INTERVAL="$2"
      shift 2
      ;;
    --eval-episodes)
      require_option_value "$@"
      EVAL_EPISODES="$2"
      shift 2
      ;;
    --select-episodes)
      require_option_value "$@"
      SELECT_EPISODES="$2"
      shift 2
      ;;
    --sweep-episodes)
      require_option_value "$@"
      SWEEP_EPISODES="$2"
      shift 2
      ;;
    --seed)
      require_option_value "$@"
      SEED="$2"
      shift 2
      ;;
    --skip-verify)
      RUN_VERIFY=0
      shift
      ;;
    --skip-tests)
      RUN_TESTS=0
      shift
      ;;
    --skip-plots)
      RUN_PLOTS=0
      shift
      ;;
    -h|--help)
      SHOW_HELP=1
      shift
      ;;
    *)
      FORWARD_ARGS+=("$1")
      shift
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

if [[ "${RUN_VERIFY}" -eq 1 && ! -x "${REPO_ROOT}/scripts/verify_stack.sh" ]]; then
  echo "Missing executable stack verifier: ${REPO_ROOT}/scripts/verify_stack.sh" >&2
  exit 1
fi

if [[ "${RUN_PLOTS}" -eq 1 && ! -x "${REPO_ROOT}/scripts/plot_training_run.sh" ]]; then
  echo "Missing executable training plotter: ${REPO_ROOT}/scripts/plot_training_run.sh" >&2
  exit 1
fi

mkdir -p "${RUN_ROOT}"

if [[ "${RUN_VERIFY}" -eq 1 ]]; then
  echo "Verifying ROS 2 and Python stack"
  "${REPO_ROOT}/scripts/verify_stack.sh"
fi

if [[ "${RUN_TESTS}" -eq 1 ]]; then
  echo "Running focused RL test suite"
  (
    cd "${REPO_ROOT}"
    source "${REPO_ROOT}/scripts/source_env.sh"
    pytest \
      src/humanoid_rl/test/test_evaluate_policy.py \
      src/humanoid_rl/test/test_evaluate_walking_baseline.py \
      src/humanoid_rl/test/test_select_best_checkpoint.py \
      src/humanoid_rl/test/test_training_experiment.py \
      src/humanoid_rl/test/test_train_locomotion_baseline_script.py \
      src/humanoid_rl/test/test_run_full_training_script.py \
      -q
  )
fi

echo "Training locomotion baseline into ${RUN_ROOT}"
"${REPO_ROOT}/scripts/train_locomotion_baseline.sh" \
  --run-root "${RUN_ROOT}" \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --rollout-steps "${ROLLOUT_STEPS}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --eval-episodes "${EVAL_EPISODES}" \
  --select-episodes "${SELECT_EPISODES}" \
  --sweep-episodes "${SWEEP_EPISODES}" \
  --seed "${SEED}" \
  "${FORWARD_ARGS[@]}"

if [[ "${RUN_PLOTS}" -eq 1 ]]; then
  echo "Generating plots in ${RUN_ROOT}/plots"
  "${REPO_ROOT}/scripts/plot_training_run.sh" --run-root "${RUN_ROOT}"
fi

echo "Full training run complete"
echo "run_root=${RUN_ROOT}"
echo "best_checkpoint=${RUN_ROOT}/best_checkpoint.json"
echo "walking_summary=${RUN_ROOT}/walking_baseline_summary.json"
if [[ "${RUN_PLOTS}" -eq 1 ]]; then
  echo "plots_dir=${RUN_ROOT}/plots"
fi
