#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${REPO_ROOT}/artifacts/standing_baseline"
TOTAL_TIMESTEPS=20000
ROLLOUT_STEPS=256
CHECKPOINT_INTERVAL=5000
EVAL_EPISODES=10
SELECT_EPISODES=10
SEED=0
SMOKE_STEPS=128
SMOKE_POLICY="zero"
RUN_SMOKE=1
SHOW_HELP=0

usage() {
  cat <<EOF
Usage: ./scripts/train_standing_baseline.sh [options]

Run the standing-baseline smoke test, PPO training, and checkpoint evaluation flow.

Options:
  --run-root PATH          Output directory for model, checkpoints, and evaluation JSON.
                           Default: ${RUN_ROOT}
  --total-timesteps N      Total PPO training timesteps. Default: ${TOTAL_TIMESTEPS}
  --rollout-steps N        Deterministic rollout steps after training. Default: ${ROLLOUT_STEPS}
  --checkpoint-interval N  Timesteps between saved checkpoints. Default: ${CHECKPOINT_INTERVAL}
  --eval-episodes N        Number of post-train evaluation episodes. Default: ${EVAL_EPISODES}
  --select-episodes N      Number of episodes per saved checkpoint during ranking.
                           Default: ${SELECT_EPISODES}
  --seed N                 Random seed. Default: ${SEED}
  --smoke-steps N          Deterministic smoke-test steps before training. Default: ${SMOKE_STEPS}
  --smoke-policy NAME      Smoke-test policy: zero or random. Default: ${SMOKE_POLICY}
  --skip-smoke             Skip the pre-train smoke test.
  -h, --help               Show this help text.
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
    --seed)
      require_option_value "$@"
      SEED="$2"
      shift 2
      ;;
    --smoke-steps)
      require_option_value "$@"
      SMOKE_STEPS="$2"
      shift 2
      ;;
    --smoke-policy)
      require_option_value "$@"
      SMOKE_POLICY="$2"
      shift 2
      ;;
    --skip-smoke)
      RUN_SMOKE=0
      shift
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

if [[ "${SMOKE_POLICY}" != "zero" && "${SMOKE_POLICY}" != "random" ]]; then
  echo "Unsupported --smoke-policy value: ${SMOKE_POLICY}" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/run_phase3_ppo.sh" ]]; then
  echo "Missing executable PPO helper: ${REPO_ROOT}/scripts/run_phase3_ppo.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/run_phase3_smoke.sh" ]]; then
  echo "Missing executable smoke helper: ${REPO_ROOT}/scripts/run_phase3_smoke.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/select_best_checkpoint.sh" ]]; then
  echo "Missing executable checkpoint selector: ${REPO_ROOT}/scripts/select_best_checkpoint.sh" >&2
  exit 1
fi

mkdir -p "${RUN_ROOT}"

if [[ "${RUN_SMOKE}" -eq 1 ]]; then
  mkdir -p "${RUN_ROOT}/smoke"
  echo "Running standing smoke test into ${RUN_ROOT}/smoke"
  "${REPO_ROOT}/scripts/run_phase3_smoke.sh" \
    --steps "${SMOKE_STEPS}" \
    --seed "${SEED}" \
    --policy "${SMOKE_POLICY}" \
    --trace-json "${RUN_ROOT}/smoke/trace.json" \
    --dump-final-observation "${RUN_ROOT}/smoke/final_observation.json"
fi

echo "Training standing baseline into ${RUN_ROOT}"
"${REPO_ROOT}/scripts/run_phase3_ppo.sh" \
  --total-timesteps "${TOTAL_TIMESTEPS}" \
  --rollout-steps "${ROLLOUT_STEPS}" \
  --seed "${SEED}" \
  --model-out "${RUN_ROOT}/model" \
  --checkpoint-dir "${RUN_ROOT}/checkpoints" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --eval-episodes "${EVAL_EPISODES}" \
  --eval-summary-json "${RUN_ROOT}/evaluation_summary.json"

echo "Ranking standing checkpoints from ${RUN_ROOT}/checkpoints"
exec "${REPO_ROOT}/scripts/select_best_checkpoint.sh" \
  --checkpoint-dir "${RUN_ROOT}/checkpoints" \
  --episodes "${SELECT_EPISODES}" \
  --seed "${SEED}" \
  --best-json "${RUN_ROOT}/best_checkpoint.json" \
  --ranking-json "${RUN_ROOT}/checkpoint_rankings.json"
