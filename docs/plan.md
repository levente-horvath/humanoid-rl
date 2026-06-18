# Research Core Plan

## Goal

Build confidence in a small MuJoCo humanoid RL environment before adding
workflow ceremony or simulator handoff.

The current target is a repeatable standing baseline. Walking, running, Gazebo
playback, and ROS runtime integration are deferred until the standing task is
boringly stable and well understood.

## Current Scope

Supported:

- MuJoCo model loading
- Gymnasium environment reset/step behavior
- observation and action contract
- reward-term inspection through smoke rollouts
- minimal PPO training
- seeded checkpoint evaluation

Deferred:

- full training-run orchestration
- periodic checkpoint ranking
- walking command sweeps
- plot dashboards
- Gazebo playback
- ROS policy deployment

## Maturity Gates

### Gate 1: Model Sanity

Exit criteria:

- MuJoCo model loads on a clean Python environment
- joint order matches `docs/joints.md`
- zero-action rollout does not immediately explode
- contacts, torso height, and upright metrics are visible in rollout traces

### Gate 2: Environment Sanity

Exit criteria:

- reset is deterministic for a fixed seed
- observation shape and action mapping are tested
- reward terms are inspectable and individually plausible
- termination happens for real falls, not harmless transients

### Gate 3: Standing Baseline

Exit criteria:

- one PPO checkpoint can reliably survive the evaluation horizon
- fall rate and mean steps are reported from seeded episodes
- reward does not reward crouching, drifting, or violent actuation
- failures can be reproduced from saved seeds

### Gate 3B: Disturbance Recovery

Exit criteria:

- timed force pulses are deterministic for a fixed seed
- checkpoint evaluations record the exact disturbance settings
- a continued PPO checkpoint improves the force threshold without regressing
  clean standing

### Gate 4: Controlled Command Experiments

Exit criteria:

- fixed low-speed commands can be evaluated one at a time
- command tracking is measured, not inferred from reward alone
- standing performance does not regress silently
- task success requires both survival and command tracking
- the first walking target is fixed at `0.06 m/s` with no yaw command

Current status: the observation includes torso-relative foot positions and
contacts, while the reference uses foot-space swing targets, planar leg IK, and
lateral weight transfer. The zero-residual reference survives 3,000 steps with
36 support alternations and 734 single-support frames. Its forward translation
still plateaus. A 100k PPO residual with 3% action authority roughly doubles the
1,000-step distance to 11.4 cm while preserving late-horizon support changes,
but reaches only `0.011 m/s`; a further 100k continuation regresses. Gate 4 has
not passed. PPO training now scales returned rewards, evaluates the starting
policy and every configured interval, preserves the highest gated checkpoint,
and stops after repeated regressions. Gate 4 still requires a best checkpoint
that reaches the command without losing sustained support changes.

Only after these gates pass should we reintroduce orchestration around longer
runs or cross-simulator playback.
