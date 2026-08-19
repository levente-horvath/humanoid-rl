# G1 Walking

A walking controller designed for the Unitree G1, sharing nothing with the
simplified humanoid's reference-gait pipeline.

## Why It Is Separate

The simplified humanoid's foot is a flat 0.28 x 0.11 m box, close to statically
stable on its own, which is what lets a hand-designed positional gait drive it.
G1 stands on four contact spheres of radius 0.005 m spanning +-0.03 m
laterally. Driving it with that reference does not produce walking: with the
step length set to zero it travels as far as with a full step, and a sevenfold
step-length reduction leaves its velocity unchanged, because the motion is a
topple rather than a gait. G1 commanded to stand survives indefinitely, so the
robot balances fine until the reference engages.

So there is no reference here. The policy commands joint targets directly and
the gait has to emerge from the reward.

## Design

- **Controlled joints.** The twelve leg joints. The waist and arms are held at
  a fixed pose; walking is a leg problem first.
- **Control rate.** 50 Hz, independent of the physics timestep.
- **Physics timestep.** 0.004 s for training, twice the throughput of the stock
  0.002 s at a mean base height within 0.4%. Verify a trained policy at the
  stock timestep before trusting it, so a gait that exploits the coarser
  integration does not pass unnoticed.
- **Action.** Twelve joint targets, offsets from the stance pose scaled by
  0.25 rad and clipped to each joint's own limit.
- **Observation.** Base angular velocity, projected gravity, velocity command,
  joint positions relative to stance, joint velocities, and the previous
  action. No gait clock: imposing a phase would reintroduce a reference.
- **Termination.** Upright cosine below 0.70, or base height below 65% of the
  stance height.

## Reward

Velocity tracking and staying upright do most of the work. The term that
produces a gait rather than a shuffle is `feet_air_time`, which credits each
touchdown for the swing time preceding it: standing still earns nothing, and
short scuffing swings earn less than deliberate steps. It is gated on a nonzero
command so it cannot be farmed by hopping in place.

The remaining terms are costs: vertical and roll/pitch motion, orientation,
base height deviation, action rate, joint velocity, joint-limit violation, and
foot slip while loaded.

## Running It

```bash
./scripts/fetch_unitree_model.sh unitree_g1
./scripts/train_g1_walk.sh --total-timesteps 20000000 --num-envs 8
```

Report velocity tracking and survival. Do not rank on distance travelled: a
falling robot covers ground, so distance rewards toppling forward, which is the
error that produced the earlier results.
