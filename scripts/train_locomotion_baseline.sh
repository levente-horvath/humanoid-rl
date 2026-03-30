#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${REPO_ROOT}/artifacts/locomotion_baseline"
TOTAL_TIMESTEPS=200000
ROLLOUT_STEPS=512
CHECKPOINT_INTERVAL=10000
EVAL_EPISODES=10
SELECT_EPISODES=10
SWEEP_EPISODES=10
SEED=0
SMOKE_STEPS=128
SMOKE_POLICY="zero"
RUN_SMOKE=1
COMMAND_X=0.15
COMMAND_YAW=0.0
SAMPLE_COMMAND=1
CURRICULUM_TIMESTEPS=50000
CURRICULUM_START_LINEAR_X_MAX=0.10
CURRICULUM_TARGET_LINEAR_X_MAX=0.30
CURRICULUM_START_YAW_MAX=0.20
CURRICULUM_TARGET_YAW_MAX=0.60
ENABLE_COMMAND_CURRICULUM=1
SHOW_HELP=0

usage() {
  cat <<EOF
Usage: ./scripts/train_locomotion_baseline.sh [options]

Train a locomotion-oriented PPO policy with periodic checkpoints and evaluation.

Options:
  --run-root PATH          Output directory for model, checkpoints, and evaluation JSON.
                           Default: ${RUN_ROOT}
  --total-timesteps N      Total PPO training timesteps. Default: ${TOTAL_TIMESTEPS}
  --rollout-steps N        Deterministic rollout steps after training. Default: ${ROLLOUT_STEPS}
  --checkpoint-interval N  Timesteps between saved checkpoints. Default: ${CHECKPOINT_INTERVAL}
  --eval-episodes N        Number of post-train evaluation episodes. Default: ${EVAL_EPISODES}
  --select-episodes N      Episodes per saved checkpoint during ranking.
                           Default: ${SELECT_EPISODES}
  --sweep-episodes N       Episodes per command during the walking baseline sweep.
                           Default: ${SWEEP_EPISODES}
  --seed N                 Random seed. Default: ${SEED}
  --smoke-steps N          Deterministic smoke-test steps before training. Default: ${SMOKE_STEPS}
  --smoke-policy NAME      Smoke-test policy: zero or random. Default: ${SMOKE_POLICY}
  --skip-smoke             Skip the pre-train smoke test.
  --command-x X            Fixed forward command when --no-sample-command is used.
                           Default: ${COMMAND_X}
  --command-yaw Z          Fixed yaw-rate command when --no-sample-command is used.
                           Default: ${COMMAND_YAW}
  --sample-command         Randomize forward and yaw commands during training and evaluation.
                           Default: enabled
  --no-sample-command      Use the fixed --command-x/--command-yaw command instead.
  --curriculum-timesteps N Expand sampled command bounds over N PPO timesteps.
                           Default: ${CURRICULUM_TIMESTEPS}
  --curriculum-start-linear-x-max X
                           Default: ${CURRICULUM_START_LINEAR_X_MAX}
  --curriculum-target-linear-x-max X
                           Default: ${CURRICULUM_TARGET_LINEAR_X_MAX}
  --curriculum-start-yaw-max Z
                           Default: ${CURRICULUM_START_YAW_MAX}
  --curriculum-target-yaw-max Z
                           Default: ${CURRICULUM_TARGET_YAW_MAX}
  --disable-command-curriculum
                           Keep sampled command bounds fixed during PPO training.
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
    --sample-command)
      SAMPLE_COMMAND=1
      shift
      ;;
    --no-sample-command)
      SAMPLE_COMMAND=0
      shift
      ;;
    --curriculum-timesteps)
      require_option_value "$@"
      CURRICULUM_TIMESTEPS="$2"
      shift 2
      ;;
    --curriculum-start-linear-x-max)
      require_option_value "$@"
      CURRICULUM_START_LINEAR_X_MAX="$2"
      shift 2
      ;;
    --curriculum-target-linear-x-max)
      require_option_value "$@"
      CURRICULUM_TARGET_LINEAR_X_MAX="$2"
      shift 2
      ;;
    --curriculum-start-yaw-max)
      require_option_value "$@"
      CURRICULUM_START_YAW_MAX="$2"
      shift 2
      ;;
    --curriculum-target-yaw-max)
      require_option_value "$@"
      CURRICULUM_TARGET_YAW_MAX="$2"
      shift 2
      ;;
    --disable-command-curriculum)
      ENABLE_COMMAND_CURRICULUM=0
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

if [[ ! -x "${REPO_ROOT}/scripts/run_phase3_smoke.sh" ]]; then
  echo "Missing executable smoke helper: ${REPO_ROOT}/scripts/run_phase3_smoke.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/select_best_checkpoint.sh" ]]; then
  echo "Missing executable checkpoint selector: ${REPO_ROOT}/scripts/select_best_checkpoint.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/run_phase3_ppo.sh" ]]; then
  echo "Missing executable PPO helper: ${REPO_ROOT}/scripts/run_phase3_ppo.sh" >&2
  exit 1
fi

if [[ ! -x "${REPO_ROOT}/scripts/evaluate_walking_baseline.sh" ]]; then
  echo "Missing executable walking evaluator: ${REPO_ROOT}/scripts/evaluate_walking_baseline.sh" >&2
  exit 1
fi

mkdir -p "${RUN_ROOT}"

if [[ "${RUN_SMOKE}" -eq 1 ]]; then
  mkdir -p "${RUN_ROOT}/smoke"
  echo "Running locomotion smoke test into ${RUN_ROOT}/smoke"
  SMOKE_CMD=(
    "${REPO_ROOT}/scripts/run_phase3_smoke.sh"
    --steps "${SMOKE_STEPS}"
    --seed "${SEED}"
    --policy "${SMOKE_POLICY}"
    --trace-json "${RUN_ROOT}/smoke/trace.json"
    --dump-final-observation "${RUN_ROOT}/smoke/final_observation.json"
  )
  if [[ "${SAMPLE_COMMAND}" -eq 1 ]]; then
    SMOKE_CMD+=(--sample-command)
  else
    SMOKE_CMD+=(--command-x "${COMMAND_X}" --command-yaw "${COMMAND_YAW}")
  fi
  "${SMOKE_CMD[@]}"
fi

echo "Training locomotion baseline into ${RUN_ROOT}"
TRAIN_CMD=(
  "${REPO_ROOT}/scripts/run_phase3_ppo.sh"
  --total-timesteps "${TOTAL_TIMESTEPS}"
  --rollout-steps "${ROLLOUT_STEPS}"
  --seed "${SEED}"
  --model-out "${RUN_ROOT}/model"
  --checkpoint-dir "${RUN_ROOT}/checkpoints"
  --checkpoint-interval "${CHECKPOINT_INTERVAL}"
  --eval-episodes "${EVAL_EPISODES}"
  --eval-summary-json "${RUN_ROOT}/evaluation_summary.json"
)

if [[ "${SAMPLE_COMMAND}" -eq 1 ]]; then
  TRAIN_CMD+=(
    --sample-command
    --curriculum-timesteps "${CURRICULUM_TIMESTEPS}"
    --curriculum-start-linear-x-max "${CURRICULUM_START_LINEAR_X_MAX}"
    --curriculum-target-linear-x-max "${CURRICULUM_TARGET_LINEAR_X_MAX}"
    --curriculum-start-yaw-max "${CURRICULUM_START_YAW_MAX}"
    --curriculum-target-yaw-max "${CURRICULUM_TARGET_YAW_MAX}"
  )
  if [[ "${ENABLE_COMMAND_CURRICULUM}" -eq 0 ]]; then
    TRAIN_CMD+=(--disable-command-curriculum)
  fi
else
  TRAIN_CMD+=(--command-x "${COMMAND_X}" --command-yaw "${COMMAND_YAW}")
fi

"${TRAIN_CMD[@]}"

echo "Ranking locomotion checkpoints from ${RUN_ROOT}/checkpoints"
SELECT_CMD=(
  "${REPO_ROOT}/scripts/select_best_checkpoint.sh"
  --checkpoint-dir "${RUN_ROOT}/checkpoints"
  --episodes "${SELECT_EPISODES}"
  --seed "${SEED}"
  --best-json "${RUN_ROOT}/best_checkpoint.json"
  --ranking-json "${RUN_ROOT}/checkpoint_rankings.json"
)
if [[ "${SAMPLE_COMMAND}" -eq 1 ]]; then
  SELECT_CMD+=(--sample-command)
else
  SELECT_CMD+=(--command-x "${COMMAND_X}" --command-yaw "${COMMAND_YAW}")
fi
"${SELECT_CMD[@]}"

cat > "${RUN_ROOT}/success_criteria.json" <<EOF
{
  "baseline": "walking_v1",
  "evaluation_horizon_steps": 1000,
  "selection_mode": "$(if [[ "${SAMPLE_COMMAND}" -eq 1 ]]; then printf '%s' "sample_command"; else printf '%s' "fixed_command"; fi)",
  "thresholds": {
    "min_success_rate": 0.8,
    "max_fall_rate": 0.2,
    "min_mean_steps_executed": 700.0,
    "min_tracking_success_rate": 0.7,
    "max_mean_abs_velocity_error": 0.15,
    "max_mean_abs_yaw_rate_error": 0.2
  },
  "cross_simulator_playback": "deferred until MuJoCo walking metrics are stable"
}
EOF

BEST_MODEL_PATH="$(python3 - "${RUN_ROOT}/best_checkpoint.json" <<'PY'
import json
import sys
from pathlib import Path

payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(payload["model_path"])
PY
)"

echo "Evaluating walking command sweep for ${BEST_MODEL_PATH}"
exec "${REPO_ROOT}/scripts/evaluate_walking_baseline.sh" \
  --model-path "${BEST_MODEL_PATH}" \
  --episodes "${SWEEP_EPISODES}" \
  --seed "${SEED}" \
  --summary-json "${RUN_ROOT}/walking_baseline_summary.json"
