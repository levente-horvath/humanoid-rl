# humanoid-rl

Small research core for teaching a simplified humanoid to stand, then eventually
walk, in MuJoCo with reinforcement learning.

The project is intentionally stripped back. The supported workflow is now:

1. inspect the MuJoCo model and joint contract
2. run deterministic smoke rollouts
3. train one PPO checkpoint
4. evaluate that checkpoint with seeded episodes

See [diagrams/research_core_workflow.md](/Users/leventehorvath/repos/humanoid-rl/diagrams/research_core_workflow.md) for the current workflow diagram.

Anything beyond that, including full training orchestration, checkpoint sweeps,
plot dashboards, and Gazebo playback, has been removed from the active workflow
until the environment and standing task are mature enough to justify it.

## Core Pieces

- `src/humanoid_rl/humanoid_rl/models/humanoid.xml`: minimal MuJoCo humanoid
- `src/humanoid_rl/humanoid_rl/env.py`: Gymnasium-compatible MuJoCo environment
- `src/humanoid_rl/humanoid_rl/gait.py`: foot-space targets and planar leg IK
- `src/humanoid_rl/humanoid_rl/policy_interface.py`: joint, observation, and action contract
- `src/humanoid_rl/humanoid_rl/train.py`: smoke rollout and reward inspection
- `src/humanoid_rl/humanoid_rl/train_ppo.py`: minimal PPO training entry point
- `src/humanoid_rl/humanoid_rl/evaluate_policy.py`: seeded checkpoint evaluation
- `src/humanoid_rl/humanoid_rl/play_policy.py`: MuJoCo viewer playback for a checkpoint
- `docs/joints.md`: canonical joint order and naming

## Setup

```bash
./scripts/bootstrap_ubuntu_24_04.sh
source ./scripts/source_env.sh
./scripts/verify_stack.sh
```

On macOS or another local machine, any Python version with wheels for `mujoco`
and `torch` should work. If the system Python is too old, use a newer Python
through your normal tooling and install `requirements.txt`.

## First Runs

Smoke-test passive standing:

```bash
./scripts/run_phase3_smoke.sh --steps 200 --policy zero
```

Run a tiny PPO experiment:

```bash
./scripts/run_phase3_ppo.sh \
  --total-timesteps 2048 \
  --model-out artifacts/ppo_humanoid_stand \
  --eval-summary-json artifacts/ppo_humanoid_stand_eval.json
```

Evaluate a saved checkpoint:

```bash
./scripts/evaluate_learned_policy.sh \
  --model-path artifacts/ppo_humanoid_stand.zip \
  --episodes 5
```

Sweep perturbation strength:

```bash
./scripts/evaluate_perturbation_sweep.sh \
  --model-path artifacts/ppo_humanoid_stand_lowstd_2k.zip \
  --episodes 10 \
  --summary-json artifacts/standing_perturbation_sweep.json
```

Fine-tune the standing checkpoint against seeded horizontal force pulses:

```bash
./scripts/run_phase3_ppo.sh \
  --resume-from artifacts/ppo_humanoid_stand_lowstd_2k.zip \
  --total-timesteps 20000 \
  --learning-rate 3e-5 \
  --disturbance-force-scale 150 \
  --disturbance-curriculum-start 50 \
  --disturbance-interval-steps 100 \
  --disturbance-duration-steps 5 \
  --model-out artifacts/ppo_humanoid_stand_robust \
  --eval-summary-json artifacts/ppo_humanoid_stand_robust_eval.json
```

Visually inspect those same force pulses:

```bash
./scripts/play_policy.sh \
  --model-path artifacts/ppo_humanoid_stand_robust.zip \
  --steps 1000 \
  --clean-reset \
  --disturbance-force-scale 150 \
  --disturbance-interval-steps 100 \
  --disturbance-duration-steps 5 \
  --hold-open
```

`disturbance-force-scale` is the maximum horizontal force in newtons. Each
pulse samples a seeded direction and a magnitude between 50% and 100% of that
scale, then applies it to the torso for the configured number of environment
steps.

Open a trained checkpoint in the MuJoCo viewer:

```bash
./scripts/play_policy.sh \
  --model-path artifacts/ppo_humanoid_stand.zip \
  --steps 1000 \
  --hold-open
```

Evaluate the phase reference without PPO residual actions:

```bash
./scripts/evaluate_reference_gait.sh \
  --steps 1000 \
  --summary-json artifacts/reference_gait_eval.json
```

## Current Intent

Standing is now the regression baseline. The active experiment is one fixed
`0.06 m/s` forward command with no yaw. Moving commands use explicit foot-space
stance and swing trajectories, planar leg inverse kinematics, and lateral
weight transfer, with PPO controlling the residual. The 50-value observation
also exposes torso-relative foot positions and contact flags so the policy can
observe whether a commanded step actually happened.

The zero-residual reference survives 1,000 steps with three support
alternations, including two in the second half, and moves about 2.5 cm forward.
It produces genuine foot lift, but the stepping fades over longer rollouts, so
it is an initializer rather than a solved walk. Fresh and standing-initialized
PPO trials remain upright but converge toward near-stationary double support;
they do not pass the controlled-command gate. A checkpoint must survive, track
velocity, and sustain support changes; standing still, rocking, shuffling, or
briefly moving before a fall does not count.
