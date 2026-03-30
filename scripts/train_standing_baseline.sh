#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${REPO_ROOT}/artifacts/standing_baseline"
TOTAL_TIMESTEPS=20000
ROLLOUT_STEPS=256
CHECKPOINT_INTERVAL=5000
EVAL_EPISODES=10
SEED=0
SHOW_HELP=0

usage() {
  cat <<EOF
Usage: ./scripts/train_standing_baseline.sh [options]

Train a baseline standing PPO policy with periodic checkpoints and evaluation.

Options:
  --run-root PATH          Output directory for model, checkpoints, and evaluation JSON.
                           Default: ${RUN_ROOT}
  --total-timesteps N      Total PPO training timesteps. Default: ${TOTAL_TIMESTEPS}
  --rollout-steps N        Deterministic rollout steps after training. Default: ${ROLLOUT_STEPS}
  --checkpoint-interval N  Timesteps between saved checkpoints. Default: ${CHECKPOINT_INTERVAL}
  --eval-episodes N        Number of post-train evaluation episodes. Default: ${EVAL_EPISODES}
  --seed N                 Random seed. Default: ${SEED}
  -h, --help               Show this help text.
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
    --rollout-steps)
      ROLLOUT_STEPS="$2"
      shift 2
      ;;
    --checkpoint-interval)
      CHECKPOINT_INTERVAL="$2"
      shift 2
      ;;
    --eval-episodes)
      EVAL_EPISODES="$2"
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

mkdir -p "${RUN_ROOT}"

exec "${REPO_ROOT}/scripts/run_phase3_ppo.sh" \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --rollout-steps "${ROLLOUT_STEPS}" \
  --seed "${SEED}" \
  --model-out "${RUN_ROOT}/model" \
  --checkpoint-dir "${RUN_ROOT}/checkpoints" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --eval-episodes "${EVAL_EPISODES}" \
  --eval-summary-json "${RUN_ROOT}/evaluation_summary.json"
