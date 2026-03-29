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
