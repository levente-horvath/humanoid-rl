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
- walking commands advance through `0.01`, `0.02`, `0.03`, then `0.06 m/s`

Current status: the observation includes torso-relative foot positions and
contacts, while the reference uses foot-space swing targets, planar leg IK, and
lateral weight transfer plus a small command-directed center-of-mass lean.
Neutral resets do not inject command-dependent lean or velocity. The
zero-residual reference uses a state-based startup hold and enters at the safer
`3*pi/2` gait phase. It survives 1,000 clean steps, changes support 12 times, and
averages `0.0180 m/s`. It survives 3,000 clean steps, travels 31.9 cm, and keeps
18 second-half support alternations. On an untouched 100-seed randomized
benchmark at `0.03 m/s`, PPO improves survival from 58% to 60%, tracking from
32% to 37%, and complete task success from 18% to 23%; locomotion remains
roughly flat at 82-83%. Survivor second-half speed is `0.0091 m/s`. Robust
`0.03 m/s` performance is therefore the active frontier before `0.06 m/s`
tracking. PPO now uses scaled rewards,
full-episode rollouts, a gait-cycle
tracking state, explicit lateral-drift failure, and protected periodic
checkpoints. A reset curriculum now closes the gap between the clean reference
and ordinary noisy starts, with checkpoint evaluation on a disjoint seed range.
Command speed ramps from `0.01` to `0.03 m/s`; survival and locomotion are hard
checkpoint guardrails, followed by task success and survivor second-half speed.
Checkpoint selection uses 100 episodes on held-out seeds to reduce selection
noise.
The policy observes gait-reference activation so it can distinguish startup
recovery from active stepping. Gate 4
also caps progress credit at commanded speed to reject ballistic reward
exploitation, and checkpoint velocity comparisons only include surviving
episodes. Gate 4 still requires a learned checkpoint to beat the neutral
reference without losing sustained support changes.

Only after these gates pass should we reintroduce orchestration around longer
runs or cross-simulator playback.
