# Package Layout

This repository is organized as a ROS 2 workspace rooted at the repository top level.

## Workspace Structure

- `src/humanoid_description`: canonical robot model, URDF/Xacro, meshes
- `src/humanoid_control`: controller configs, limits, `ros2_control` wiring
- `src/humanoid_gazebo`: Gazebo worlds, launch files, simulator integration
- `src/humanoid_bringup`: top-level launch entry points
- `src/humanoid_policy`: ROS 2 policy inference package
- `src/humanoid_rl`: MuJoCo training environment and RL scripts

## Package Boundaries

`humanoid_description`

- owns joint names and link naming conventions
- publishes shared robot description assets

`humanoid_control`

- owns controller manager configuration
- owns command/state interface assumptions

`humanoid_gazebo`

- owns Gazebo-specific simulation launch and world files
- should not redefine robot semantics already owned by `humanoid_description`

`humanoid_bringup`

- owns user-facing launch entry points that compose other packages

`humanoid_policy`

- owns policy loading, observation adaptation, and ROS 2 runtime inference

`humanoid_rl`

- owns MuJoCo task definitions, reward design, training loops, and evaluation

## Immediate Next Step

Phase 1 should start by defining:

- the initial joint list
- the lower-body-first humanoid kinematic structure
- the canonical ordering shared by URDF, MuJoCo, and policy checkpoints

