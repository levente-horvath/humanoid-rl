# humanoid-rl

Small research core for teaching a simplified humanoid to stand, then eventually
walk, in MuJoCo with reinforcement learning.

The project is intentionally stripped back. The supported workflow is now:

1. inspect the MuJoCo model and joint contract
2. run deterministic smoke rollouts
3. train one PPO checkpoint
4. evaluate that checkpoint with seeded episodes

Anything beyond that, including full training orchestration, checkpoint sweeps,
plot dashboards, and Gazebo playback, has been removed from the active workflow
until the environment and standing task are mature enough to justify it.

## Core Pieces

- `src/humanoid_rl/humanoid_rl/models/humanoid.xml`: minimal MuJoCo humanoid
- `src/humanoid_rl/humanoid_rl/env.py`: Gymnasium-compatible MuJoCo environment
- `src/humanoid_rl/humanoid_rl/policy_interface.py`: joint, observation, and action contract
- `src/humanoid_rl/humanoid_rl/train.py`: smoke rollout and reward inspection
- `src/humanoid_rl/humanoid_rl/train_ppo.py`: minimal PPO training entry point
- `src/humanoid_rl/humanoid_rl/evaluate_policy.py`: seeded checkpoint evaluation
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

## Current Intent

The next milestone is not a full walking pipeline. It is a boring, repeatable
standing baseline with reward terms and failure modes that are easy to inspect.
Walking commands remain available in the observation contract for experiments,
but they are not treated as a mature baseline.
