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

The reference uses a small symmetric hip-roll stance (`0.01 rad`) with opposite
ankle counter-roll. This establishes knee clearance during the settling hold,
while the common-mode lateral gait motion remains responsible for balance. Use
`--stance-roll` to sweep the width without retraining PPO.

Run the guarded `0.03 m/s` robustness curriculum:

```bash
./scripts/run_phase3_ppo.sh \
  --command-x 0.03 \
  --command-curriculum-start 0.01 \
  --command-curriculum-fraction 0.5 \
  --reset-curriculum \
  --reset-curriculum-fraction 0.5 \
  --min-survival-rate 0.5 \
  --min-locomotion-rate 0.8 \
  --eval-seed 10000 \
  --action-scale 0.10 \
  --sagittal-action-ratio 0.25 \
  --reward-scale 0.01 \
  --total-timesteps 100000 \
  --ppo-rollout-steps 1024 \
  --learning-rate 1e-4 \
  --gamma 0.999 \
  --gae-lambda 0.97 \
  --log-std-init -2.5 \
  --rollout-steps 1000 \
  --eval-episodes 100 \
  --eval-interval 20000 \
  --eval-patience 3 \
  --checkpoint-eval-episodes 100 \
  --model-out artifacts/ppo_humanoid_walk_latest \
  --best-model-out artifacts/ppo_humanoid_walk_best \
  --eval-history-json artifacts/ppo_humanoid_walk_history.json \
  --eval-summary-json artifacts/ppo_humanoid_walk_latest_eval.json
```

Periodic evaluation scores survival and sustained stepping before velocity. It
evaluates timestep zero, writes improvements to `ppo_humanoid_walk_best.zip`,
and stops after the configured number of regressions. `ppo_humanoid_walk_latest.zip`
is retained for diagnosis but must not replace the best checkpoint.
`--reset-curriculum` starts training from clean resets and linearly introduces
the environment's joint, base-pose, tilt, and push randomization. Checkpoint
evaluation uses the full target randomization. By default it reaches full
randomization halfway through training, leaving the second half to optimize on
the target distribution. Early-stopping patience starts only after that ramp is
complete. Forward-progress reward is capped at commanded speed, and checkpoint
tie-breaking uses survivor-conditioned velocity, so launch-and-fall
trajectories cannot masquerade as progress.
Low-speed command tracking uses a two-second velocity filter and a tolerance
scaled to the command magnitude. This prevents the reference gait's normal
within-step velocity oscillation from dominating the learning signal.
The command curriculum simultaneously advances from `0.01` to `0.03 m/s`.
Checkpoints below the survival or locomotion guardrails are ranked only by
those gates; once feasible, task success and survivor second-half velocity
select the best model.

The policy is a residual controller around the reference gait. Use
`--sagittal-action-ratio 0.25` for the current research recipe so PPO can trim
hip, knee, and ankle pitch targets without replacing the leg trajectory.
`--sagittal-action-curriculum-start` can ramp that authority during an
experiment. Full authority is supported, but current 100-seed audits show that
it reduces robustness.

The experimental `--action-mode structured` replaces the 14 independent joint
actions with six gait coordinates:

1. left foot placement
2. left leg extension
3. right foot placement
4. right leg extension
5. coordinated lateral balance
6. coordinated forward lean

Zero structured action exactly reproduces the reference gait. Structured
checkpoints must also be evaluated and played with `--action-mode structured`;
their policy heads are intentionally incompatible with joint-action
checkpoints.

Structured actions are deliberately trim-sized: full normalized authority can
shift a foot by 5 cm, change leg extension by 2.5 cm, add 0.05 rad of lateral
balance, or add 0.03 rad of forward lean before `--action-scale` is applied.
The earlier values were four to five times larger and allowed small PPO errors
to overwhelm the reference trajectory.

## Current Intent

Standing is now the regression baseline. The walking curriculum validates
`0.01`, `0.02`, then `0.03 m/s` commands with no yaw. Moving commands use
explicit foot-space stance and swing trajectories, planar leg inverse
kinematics, lateral weight transfer, and a small command-directed center-of-mass
lean, with PPO controlling the residual. The
54-value observation
also exposes episode-relative planar position, torso-relative foot positions,
contact flags, and gait-reference activation so the policy can observe drift,
whether a commanded step happened, and whether startup recovery has handed
control to the gait.

Resets are neutral: commands do not inject initial torso lean or forward
velocity. Startup waits at least 25 steps for torso tilt and base motion to
settle, forces engagement by step 200, and begins from the empirically safer
`3*pi/2` gait phase. At the reference evaluator's `0.06 m/s` command, a clean
zero-residual rollout survives 1,000 steps, moves 18.8 cm forward, and drifts
3.0 cm laterally. It survives 3,000 steps and travels 33.4 cm while continuing
to alternate support. This is sustained stepping, but still slow.

On fresh 100-seed randomized audits at `0.03 m/s`, the robust reference and
25%-authority policy are around 81-82% survival with survivor speed near
`0.012 m/s`. A staged ramp to full sagittal authority fell to 78% survival and
70% locomotion on a disjoint audit, so that checkpoint was rejected. Two
follow-up PPO runs with a command-aligned tracking reward also failed to beat
their timestep-zero checkpoint. Robust `0.03 m/s` performance is therefore
still the active gate before moving toward `0.06 m/s`. A checkpoint must
survive, track episode mean velocity, and sustain support changes; standing
still, rocking, shuffling, or briefly moving before a fall does not count.

The first structured PPO run stayed much closer to the reference than the
14-joint runs. On a 300-seed audit it reached 83.0% survival, 33.7% tracking,
and 27.0% task success. The zero-residual reference reached 84.7%, 32.3%, and
27.0% on the same seeds. This validates the safer action parameterization but
does not yet demonstrate a learned improvement. The next structured experiment
should target perturbation recovery rather than relearning nominal walking.

The reference now also establishes a `0.01 rad` symmetric stance during the
startup hold. A randomized sweep kept survival unchanged in its comparison
sample while increasing survivor travel from 11.9 cm to 16.2 cm over 1,000
steps. Larger stance rolls moved farther but reduced survival. With trim-sized
structured authority, a fresh 100-seed audit tied the existing PPO checkpoint
and its zero-residual reference at 80% survival; PPO therefore remains
unpromoted rather than receiving credit for the reference improvement.
