# humanoid-rl

Simulation-only humanoid locomotion project built around:

- ROS 2 Jazzy
- `ros2_control`
- Gazebo Harmonic
- MuJoCo
- PPO-based reinforcement learning

The goal is to train a humanoid to stand, walk, and eventually run in simulation while keeping ROS 2 as the system backbone.

## Architecture

This project uses a split-simulator architecture:

- `Gazebo + ROS 2` for robot integration, controllers, launch flows, TF, and ROS-native tooling
- `MuJoCo + RL` for efficient humanoid locomotion training
- `ROS 2 policy runtime` for loading trained policies and exposing them through ROS 2 interfaces

The key rule is to keep the observation and action semantics aligned across training and runtime.

The first model baseline is now a minimal humanoid with:

- torso root body
- two 5-DoF legs
- two simplified 2-DoF arms

See [docs/joints.md](/Users/leventehorvath/repos/humanoid-rl/docs/joints.md) for the canonical joint contract.

Current simulation status:

- canonical joint contract exists
- matching URDF and MuJoCo model exist
- Gazebo Harmonic bringup now includes `ros2_control`, spawn flow, and baseline controllers
- MuJoCo standing and walking baselines now have reproducible helper workflows, checkpoint selection, and evaluation summaries

## Planned Packages

- `humanoid_description`: URDF/Xacro, meshes, joint naming, kinematic layout
- `humanoid_control`: `ros2_control` hardware abstractions, controller configs, limits
- `humanoid_gazebo`: Gazebo worlds, launch files, simulator-specific integration
- `humanoid_rl`: MuJoCo environment, reward shaping, PPO training, evaluation
- `humanoid_policy`: ROS 2 node for policy inference and command publishing
- `humanoid_bringup`: top-level launch and orchestration

## Delivery Phases

1. Repository scaffolding and workspace layout
2. Humanoid model definition and naming conventions
3. Gazebo simulation with `ros2_control`
4. MuJoCo training environment
5. PPO baseline for stand and walk
6. Commanded-speed locomotion and running
7. ROS 2 policy deployment and cross-simulator validation

See [docs/plan.md](/Users/leventehorvath/repos/humanoid-rl/docs/plan.md) for the detailed roadmap.
See [docs/packages.md](/Users/leventehorvath/repos/humanoid-rl/docs/packages.md) for the Phase 0 workspace layout.

## Ubuntu 24.04 Bootstrap

This workspace targets Ubuntu 24.04 with:

- ROS 2 Jazzy
- Gazebo Harmonic via the ROS Jazzy `ros_gz` packages
- `ros2_control` and `gz_ros2_control`
- a local Python virtualenv for MuJoCo and PPO tooling

Bootstrap the machine and workspace with:

```bash
./scripts/bootstrap_ubuntu_24_04.sh
```

Then source the environment before using the workspace:

```bash
source /opt/ros/jazzy/setup.bash
source install/setup.bash
source .venv/bin/activate
```
