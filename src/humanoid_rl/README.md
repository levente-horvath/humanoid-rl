# humanoid_rl

Research package for the MuJoCo humanoid environment, minimal PPO training, and
seeded policy evaluation.

## Contents

- `humanoid_rl/models/humanoid.xml`: MuJoCo model matching the joint contract in `docs/joints.md`
- `humanoid_rl/env.py`: Gymnasium environment backed by MuJoCo
- `humanoid_rl/policy_interface.py`: shared observation/action helpers
- `humanoid_rl/train.py`: rollout smoke test
- `humanoid_rl/train_ppo.py`: single-checkpoint PPO trainer
- `humanoid_rl/evaluate_policy.py`: deterministic or stochastic checkpoint evaluator
- `humanoid_rl/play_policy.py`: MuJoCo viewer playback for trained checkpoints

## Commands

```bash
source ./scripts/source_env.sh
./scripts/run_phase3_smoke.sh --steps 500 --seed 0 --policy zero
./scripts/run_phase3_ppo.sh --total-timesteps 2048 --model-out artifacts/ppo_humanoid_stand
./scripts/evaluate_learned_policy.sh --model-path artifacts/ppo_humanoid_stand.zip --episodes 5
./scripts/evaluate_perturbation_sweep.sh --model-path artifacts/ppo_humanoid_stand.zip --episodes 10
./scripts/play_policy.sh --model-path artifacts/ppo_humanoid_stand.zip --steps 1000 --hold-open
```

Useful smoke-test options:

- `--policy zero`: hold the nominal action and inspect passive stability
- `--policy random --action-scale 0.15`: test small random perturbations
- `--trace-json /tmp/rollout.json`: save per-step diagnostics
- `--dump-final-observation /tmp/final_obs.json`: inspect the observation vector

Useful PPO options:

- `--total-timesteps`: keep this small while debugging the environment
- `--command-x` and `--command-yaw`: fixed command channels for controlled experiments
- `--sample-command`: sample commands at reset, still experimental
- `--eval-summary-json`: save aggregate evaluation metrics for the final checkpoint

## Boundary

This package no longer owns walking-baseline sweeps, checkpoint ranking,
plot-generation workflows, or Gazebo playback. Those were removed from the
supported path because they made the project look more mature than the standing
environment currently is.
