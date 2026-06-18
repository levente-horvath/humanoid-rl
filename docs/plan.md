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
Neutral resets do not inject command-dependent lean or velocity. The robust
reference uses a state-based startup hold, enters at the safer `3*pi/2` gait
phase, and runs a `0.65 s` period with `0.05 m` steps and `0.0085 rad` forward
lean. At a `0.06 m/s` command it travels 18.8 cm over 1,000 clean steps and
33.4 cm over 3,000 steps while continuing to alternate support.

The learned controller is explicitly residual. Sagittal pitch authority can be
bounded independently and ramped during training; `0.25` is the current safe
research setting. A 25%-to-100% authority curriculum produced a stronger
in-distribution checkpoint but regressed to 78% survival and 70% locomotion on
fresh seeds, below the pitch-locked reference, so it was rejected. Low-speed
command tracking now uses a command-scaled tolerance and a two-second velocity
filter instead of treating gait-cycle velocity oscillation as tracking error.
Two guarded retraining probes still selected timestep zero as best. This is
useful negative evidence: the next gate is a lower-dimensional or otherwise
structured residual action parameterization, not a longer version of the same
14-joint PPO run.

That lower-dimensional path now exists as `action_mode=structured`. It exposes
six coordinated gait residuals for bilateral foot placement, bilateral leg
extension, lateral balance, and forward lean. Zero action is exactly the
reference gait, and all evaluation and playback tools carry the mode
explicitly. The first 100k-step run remained close to the reference instead of
overwriting it. On 300 fresh seeds it traded 1.7 percentage points of survival
for 1.4 points of tracking while task success stayed equal at 27%. This is not
enough to promote the checkpoint, but it validates the parameterization.

The next experiment should keep nominal walking fixed and train the structured
policy on timed horizontal disturbances. Success means improving recovery over
the zero-residual reference without reducing clean-seed survival.

The nominal reference now includes a small persistent stance roll, and the
structured residual scales have been reduced to trim authority. An attempted
60k-step adaptation with the previous oversized controls regressed, while the
trimmed existing policy tied the zero-residual reference on a fresh 100-seed
audit. Do not promote the adaptation artifacts; use the zero-residual result as
the gate for the next reward or disturbance experiment.

The next nominal gait revision adds low-pass sagittal velocity feedback and
raises stride and swing clearance together. On a same-seed 100-episode audit,
survivor distance rose from 12.3 cm to 17.9 cm and late survivor velocity from
0.014 to 0.018 m/s, while survival changed from 78% to 77%. A clean rollout
travels 22.5 cm in 1,000 steps. The structured checkpoint remains effectively
neutral against this reference, so these gains belong to the gait controller.

The active default then moves to an explicitly aggressive operating point:
0.75 s period, 8 cm stride, 2.5 cm clearance, and stronger base lean. Clean
second-half velocity reaches `0.033 m/s` and clean distance reaches 23.6 cm.
Randomized survival falls to roughly 37-45%, an accepted tradeoff for this
iteration rather than a robustness regression being hidden as progress.

Two 80k-step recovery probes tested whether PPO could recover that lost
robustness. Continuing the old structured checkpoint while introducing 25 N
pushes regressed to 28% survival. A fresh policy with reset randomization and
residual authority both ramped from zero reached 53% survival on its checkpoint
seeds, but only 36% on 100 fresh seeds. The same fresh seeds gave the neutral
reference 35% survival, with effectively identical survivor speed (0.0184
versus 0.0180 m/s). Neither checkpoint is promoted. The curriculum mechanism is
retained, but the result says the six residual coordinates are barely affecting
the robust survivors while failed episodes still exploit unstable acceleration.

The next learning experiment should therefore target failure recovery directly:
train on short state-triggered recovery windows or add an explicit lateral and
tilt recovery objective, then require a paired fresh-seed improvement over the
neutral reference. More timesteps on the current whole-episode reward are not
justified by these results.

The explicit recovery objective is now available as an opt-in signed potential
term. Its first implementation saturated into a noisy sign signal and was
rejected. After replacing the hard clipping with a smooth bounded transform,
only 12 of 1,000 diagnostic steps saturated. A controlled 60k-step rerun still
selected timestep zero: survival was 43% before learning and 42% at 20k, 40k,
and 60k. This is stronger evidence that state distribution, rather than reward
resolution, is the blocker. The next experiment must oversample short recovery
windows after meaningful perturbations instead of running another nominal
whole-episode PPO ablation.

Recovery-window sampling now supports a one-shot disturbance at a configured
step and an independently shortened training horizon. An 80k-step experiment
used 300-step episodes, a five-step 25 N pulse at step 100, and gradual force,
reset, and residual-authority curricula. Its selected checkpoint improved from
41% to 42% survival on checkpoint seeds. On 300 fresh paired seeds, however,
the learned policy survived 136 episodes and the neutral reference survived
135; over the final 200 seeds both scored exactly 40.5%, with one unique save
and one unique loss each. This is not promoted. The experiment confirms that
the sampler works, but the current six-coordinate residual has too little
effective influence to produce a repeatable recovery advantage.

The next architectural question is now narrower: expose a recovery action that
directly changes lateral foot placement or stance timing after a push, then
repeat the paired one-shot-pulse gate. Additional reward tuning or longer runs
with the current action coordinates are not supported by the evidence.

An eight-coordinate `recovery` action mode now implements the first half of
that question. It adds independent left/right lateral hip-and-ankle trims with
more authority than the coordinated balance trim, while preserving exact
zero-action equivalence and compatibility with six-coordinate checkpoints.
Its recovery-window training comparison is pending: the first local attempt
was stopped at 4k steps because physics throughput dropped from roughly
700 FPS to 30-50 FPS while the visual workload was still active. No partial
checkpoint from that run should be evaluated or promoted.

PPO uses scaled rewards, full-episode rollouts, a gait-cycle tracking state,
explicit lateral-drift failure, and protected periodic checkpoints. Reset and
command curricula close the gap between clean and noisy starts. Survival and
locomotion are hard checkpoint guardrails, followed by task success and
survivor second-half speed. Checkpoint selection uses 100 episodes on held-out
seeds to reduce selection noise.
The policy observes gait-reference activation so it can distinguish startup
recovery from active stepping. Gate 4
also caps progress credit at commanded speed to reject ballistic reward
exploitation, and checkpoint velocity comparisons only include surviving
episodes. Gate 4 still requires a learned checkpoint to beat the neutral
reference without losing sustained support changes.

Only after these gates pass should we reintroduce orchestration around longer
runs or cross-simulator playback.
