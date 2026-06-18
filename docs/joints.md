# Joint Contract

This document defines the canonical joint naming and ordering for the initial humanoid model.

The goal is to keep a single source of truth shared by:

- URDF/Xacro
- MuJoCo
- controller configuration
- policy checkpoints
- observation and action adapters

## Initial Scope

The first model is a minimal humanoid with:

- torso
- two 5-DoF legs
- two simplified 2-DoF arms

This gives us enough structure to start locomotion work while avoiding early complexity from hands, neck, or detailed feet.

## Canonical Joint Order

1. `left_hip_roll_joint`
2. `left_hip_pitch_joint`
3. `left_knee_pitch_joint`
4. `left_ankle_pitch_joint`
5. `left_ankle_roll_joint`
6. `right_hip_roll_joint`
7. `right_hip_pitch_joint`
8. `right_knee_pitch_joint`
9. `right_ankle_pitch_joint`
10. `right_ankle_roll_joint`
11. `left_shoulder_pitch_joint`
12. `left_elbow_pitch_joint`
13. `right_shoulder_pitch_joint`
14. `right_elbow_pitch_joint`

## Design Notes

- Leg joints are ordered left then right to make policy outputs predictable.
- Arm joints are present so the morphology already has stabilization degrees of freedom, even if locomotion initially ignores them.
- Yaw joints are intentionally omitted from the first model to reduce control complexity.
- The torso is the root body in both URDF and MuJoCo.

## Policy Observation Order

The current 54-value observation is ordered as:

1. 14 joint positions
2. 14 joint velocities
3. base quaternion (`w`, `x`, `y`, `z`)
4. base linear velocity (`x`, `y`, `z`) in the MuJoCo world frame
5. gait-cycle low-pass forward velocity used by command tracking
6. base angular velocity (`x`, `y`, `z`)
7. base planar position relative to the episode start (`x`, `y`)
8. left and right foot positions relative to the torso, in the torso frame
9. left and right foot-contact flags
10. forward-velocity and yaw-rate commands
11. gait-reference activation (`0` during startup hold, `1` at full engagement)
12. gait clock (`sin(phase)`, `cos(phase)`)

Changing this order or size invalidates existing PPO checkpoints.
