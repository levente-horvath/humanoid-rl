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

Recommended end-to-end walking run:

```bash
./scripts/run_full_training.sh --run-root artifacts/full_training_run
```

That wrapper runs stack verification, the focused RL pytest suite, locomotion
training, checkpoint selection, fixed-command walking evaluation, and training
plots in one command. Use `--skip-tests`, `--skip-plots`, or `--skip-verify`
when you want a faster iteration loop.

Minimal PPO training:

```bash
./scripts/run_phase3_ppo.sh --total-timesteps 2048 --model-out artifacts/ppo_humanoid_stand
```

Baseline standing run with checkpoints:

```bash
./scripts/train_standing_baseline.sh --run-root artifacts/standing_baseline
```

The standing helper now writes a reproducible run directory with:

- `smoke/trace.json`: per-step diagnostics from the pre-train smoke rollout
- `smoke/final_observation.json`: the final observation vector from the smoke rollout
- `model.zip`: the final PPO checkpoint
- `checkpoints/`: periodic PPO checkpoints saved during training
- `evaluation_summary.json`: aggregated metrics for the final checkpoint
- `checkpoint_rankings.json`: ranked summaries for the saved checkpoints
- `best_checkpoint.json`: the checkpoint selected by standing success, fall rate, steps, then reward

Suggested standing workflow:

```bash
source ./scripts/source_env.sh
./scripts/verify_stack.sh
pytest src/humanoid_rl/test/test_evaluate_policy.py \
       src/humanoid_rl/test/test_select_best_checkpoint.py \
       src/humanoid_rl/test/test_training_experiment.py \
       src/humanoid_rl/test/test_train_standing_baseline_script.py -q
./scripts/train_standing_baseline.sh --run-root artifacts/standing_baseline --seed 0
./scripts/evaluate_learned_policy.sh \
  --model-path artifacts/standing_baseline/model.zip \
  --episodes 10 \
  --summary-json artifacts/standing_baseline/manual_eval_summary.json
```

Current standing success criteria for this baseline:

- `success_rate` close to `1.0` over `max_steps=1000`
- `fall_rate` close to `0.0`
- `mean_steps_executed` close to the evaluation horizon
- final torso height and upright cosine staying near the nominal standing posture

Baseline locomotion run with checkpoints:

```bash
./scripts/train_locomotion_baseline.sh --run-root artifacts/locomotion_baseline
```

The locomotion helper now writes a reproducible walking run directory with:

- `smoke/trace.json`: optional pre-train rollout diagnostics
- `smoke/final_observation.json`: final policy observation from the smoke rollout
- `model.zip`: the final PPO checkpoint
- `checkpoints/`: periodic PPO checkpoints saved during training
- `evaluation_summary.json`: aggregate metrics for the final checkpoint under the training command mode
- `checkpoint_rankings.json`: ranked summaries for saved checkpoints
- `best_checkpoint.json`: the selected checkpoint for walking follow-up evaluation
- `success_criteria.json`: walking thresholds plus the explicit note that Gazebo playback is deferred
- `walking_baseline_summary.json`: fixed-command sweep results for the best checkpoint

Suggested walking workflow:

```bash
source ./scripts/source_env.sh
./scripts/verify_stack.sh
pytest src/humanoid_rl/test/test_evaluate_policy.py \
       src/humanoid_rl/test/test_evaluate_walking_baseline.py \
       src/humanoid_rl/test/test_training_experiment.py \
       src/humanoid_rl/test/test_train_locomotion_baseline_script.py -q
./scripts/train_locomotion_baseline.sh --run-root artifacts/locomotion_baseline --seed 0
./scripts/evaluate_walking_baseline.sh \
  --model-path artifacts/locomotion_baseline/model.zip \
  --summary-json artifacts/locomotion_baseline/manual_walking_summary.json
```

If you do not need the manual step-by-step flow, the equivalent one-shot command is:

```bash
./scripts/run_full_training.sh --run-root artifacts/full_training_run
```

Current walking success criteria for this baseline:

- `success_rate >= 0.8`
- `fall_rate <= 0.2`
- `mean_steps_executed >= 700`
- `tracking_success_rate >= 0.7`
- `mean_abs_velocity_error <= 0.15`
- `mean_abs_yaw_rate_error <= 0.2`

These thresholds are evaluated across the default command sweep:

- `[0.0, 0.0]`
- `[0.1, 0.0]`
- `[0.2, 0.0]`
- `[0.15, 0.15]`
- `[0.15, -0.15]`

Walking training now uses a sampled-command curriculum by default so the reset command range starts narrower and expands toward the full low-speed walking bounds during the first `50_000` PPO timesteps. Use `--disable-command-curriculum` to compare against a fixed sampled range.

Learned runtime bringup:

```bash
./scripts/run_sim_with_policy.sh policy_mode:=learned policy_model_path:=/abs/path/to/model.zip
./scripts/run_best_checkpoint_in_gazebo.sh --best-json artifacts/locomotion_baseline/best_checkpoint.json
./scripts/run_walking_best_checkpoint_in_gazebo.sh --command-x 0.15 --command-yaw 0.0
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
- `--summary-json artifacts/run/walking_baseline_summary.json` on `evaluate_walking_baseline.sh`: dump fixed-command walking sweep results
- `--ranking-json /tmp/checkpoint_rankings.json`: dump ranked checkpoint summaries
- `--best-json /tmp/best_checkpoint.json`: dump the single best checkpoint summary

Useful training outputs:

- `--checkpoint-dir artifacts/run/checkpoints --checkpoint-interval 5000`: save periodic PPO checkpoints
- `--eval-summary-json artifacts/run/evaluation_summary.json`: dump aggregate metrics for the final checkpoint

Current limitations:

- the full standing workflow still depends on a built ROS 2 workspace plus a project `.venv` containing MuJoCo, Gymnasium, Stable-Baselines3, Torch, and optionally Matplotlib
- the checked-in tests above validate evaluation, checkpoint-selection, and checkpoint-path logic without requiring MuJoCo or a trained checkpoint, but they do not replace a live MuJoCo standing run

The observation now carries:

- joint positions
- joint velocities
- base quaternion
- base angular velocity
- commanded forward velocity and yaw rate

The action now represents normalized joint-position targets centered on the nominal standing pose. MuJoCo training and ROS runtime inference both map policy outputs through the same joint-limit-aware conversion.

The task now uses mildly randomized base pose and push-style reset velocities by default, and the reward includes stability, command tracking, command-aware pose regularization, and action smoothness shaping so walking commands are not optimized like a pure standing controller. Evaluation summaries now also expose forward distance, lateral displacement, mean forward velocity, and absolute command-tracking errors so walking progress can be judged directly instead of inferred from reward alone.

The locomotion path can expand sampled command bounds with a PPO curriculum before evaluating the best checkpoint against a fixed walking command sweep.

The policy observation contract intentionally excludes foot-contact placeholders so MuJoCo training and ROS runtime inference use the same inputs. Retrain learned checkpoints after this change.

The PPO path expects `stable-baselines3` and `torch` to be installed in `.venv`.

Cross-simulator playback risks that still remain after the ROS handoff is wired:

- Gazebo uses `joint_trajectory_controller` position tracking rather than MuJoCo's exact actuator dynamics
- IMU timing, filtering, and reference-frame details can diverge from the MuJoCo base-state signal used in training
- the runtime observation still excludes explicit foot-contact inputs, so the policy cannot compensate for simulator-specific contact-model differences
