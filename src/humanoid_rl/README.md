# humanoid_rl

Owns MuJoCo environments, training loops, reward definitions, and evaluation.

Current contents:

- `models/humanoid.xml`: first MuJoCo humanoid model matching the canonical joint contract
- `humanoid_rl/env.py`: Gymnasium-compatible standing environment backed by MuJoCo
- `humanoid_rl/train.py`: rollout smoke-test entry point for inspecting reward terms
- `humanoid_rl/train_ppo.py`: minimal PPO trainer for the MuJoCo environment
- `humanoid_rl/evaluate_policy.py`: seeded checkpoint evaluator with aggregated standing metrics
- `humanoid_rl/select_best_checkpoint.py`: checkpoint-directory evaluator and best-checkpoint selector
- `humanoid_rl/policy_interface.py`: shared observation and action contract used by both training and ROS runtime inference

Example usage:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source .venv/bin/activate
ros2 run humanoid_rl train --steps 500 --seed 0
```

For repo-local development, prefer the helper script so the RL code runs with the
project virtualenv interpreter instead of the ROS system Python:

```bash
./scripts/run_phase3_smoke.sh --steps 500 --seed 0
```

Environment and stack checks:

```bash
source ./scripts/source_env.sh
./scripts/verify_stack.sh
```

Minimal PPO training:

```bash
./scripts/run_phase3_ppo.sh --total-timesteps 2048 --model-out artifacts/ppo_humanoid_stand
```

Baseline standing run with checkpoints:

```bash
./scripts/train_standing_baseline.sh --run-root artifacts/standing_baseline
```

Baseline locomotion run with checkpoints:

```bash
./scripts/train_locomotion_baseline.sh --run-root artifacts/locomotion_baseline
```

Learned runtime bringup:

```bash
./scripts/run_sim_with_policy.sh policy_mode:=learned policy_model_path:=/abs/path/to/model.zip
```

Checkpoint evaluation:

```bash
./scripts/evaluate_learned_policy.sh --model-path artifacts/ppo_humanoid_stand.zip --episodes 10
```

Checkpoint selection:

```bash
./scripts/select_best_checkpoint.sh --checkpoint-dir artifacts/standing_baseline/checkpoints --episodes 10
```

Useful rollout options:

- `--policy zero`: hold zero actions to inspect passive stability
- `--command-x 0.2 --command-yaw 0.0`: run with an explicit forward/yaw command
- `--sample-command`: randomize the commanded forward velocity and yaw rate at reset
- `--trace-json /tmp/rollout.json`: dump per-step reward and state diagnostics
- `--dump-final-observation /tmp/final_obs.json`: dump the final observation vector

Useful evaluation outputs:

- `--summary-json /tmp/eval_summary.json`: dump aggregate checkpoint metrics
- `--episodes-json /tmp/eval_episodes.json`: dump per-episode metrics for later comparison
- `--ranking-json /tmp/checkpoint_rankings.json`: dump ranked checkpoint summaries
- `--best-json /tmp/best_checkpoint.json`: dump the single best checkpoint summary

Useful training outputs:

- `--checkpoint-dir artifacts/run/checkpoints --checkpoint-interval 5000`: save periodic PPO checkpoints
- `--eval-summary-json artifacts/run/evaluation_summary.json`: dump aggregate metrics for the final checkpoint

The observation now carries:

- joint positions
- joint velocities
- base quaternion
- base angular velocity
- commanded forward velocity and yaw rate

The action now represents normalized joint-position targets centered on the nominal standing pose. MuJoCo training and ROS runtime inference both map policy outputs through the same joint-limit-aware conversion.

The task now uses mildly randomized base pose and push-style reset velocities by default, and the reward includes stability, command tracking, command-aware pose regularization, and action smoothness shaping so walking commands are not optimized like a pure standing controller.

The policy observation contract intentionally excludes foot-contact placeholders so MuJoCo training and ROS runtime inference use the same inputs. Retrain learned checkpoints after this change.

The PPO path expects `stable-baselines3` and `torch` to be installed in `.venv`.
