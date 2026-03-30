# Project Plan

## Goal

Build a simulation-only humanoid locomotion stack that:

- uses ROS 2 Jazzy as the core robotics framework
- uses Gazebo Harmonic for ROS-native robot simulation
- uses MuJoCo for reinforcement learning training
- trains a humanoid to stand, walk, and later run
- deploys trained policies through ROS 2 nodes

## Why This Stack

This split keeps each tool focused on what it does best:

- `ROS 2 + Gazebo` gives us a clean robotics software architecture from the start
- `MuJoCo` gives us a faster and more practical training environment for humanoid locomotion
- `PPO` gives us a strong baseline that is easy to debug before trying more advanced methods

## System Architecture

### ROS 2 side

Responsible for:

- robot description
- controller definitions
- simulation launch and orchestration
- state publication and introspection
- runtime policy inference

Planned packages:

- `humanoid_description`
- `humanoid_control`
- `humanoid_gazebo`
- `humanoid_policy`
- `humanoid_bringup`

### RL side

Responsible for:

- MuJoCo model and task environment
- observation construction
- reward computation
- termination logic
- PPO training and evaluation

Planned package:

- `humanoid_rl`

### Interface contract

The same semantic interfaces should exist in both training and runtime:

- observations:
  - joint positions
  - joint velocities
  - base orientation
  - base angular velocity
  - commanded linear velocity
  - commanded yaw rate
  - contact or phase features are optional and currently deferred so training and runtime share the same minimal baseline observation
- actions:
  - preferred initial choice: target joint position offsets or target joint positions
  - deferred choice: direct torque control after the baseline is stable

## Design Principles

1. Start with the simplest policy/control loop that can work.
2. Keep one canonical joint naming scheme across URDF, MuJoCo, ROS topics, and checkpoints.
3. Prefer stable walking before pursuing visually impressive motion.
4. Add realism only after baseline locomotion exists.
5. Keep Gazebo integration and MuJoCo training coupled by interface contract, not by forcing one simulator to do everything.

## Phased Roadmap

## Phase 0: Foundation

Outcome:

- repository structure is created
- tooling decisions are locked in
- package boundaries are clear

Tasks:

- create a ROS 2 workspace layout
- define package names and ownership
- choose Python-first or mixed Python/C++ implementation boundaries
- define coding, config, and naming conventions

Exit criteria:

- repo contains initial package skeletons
- top-level bringup plan is documented

## Phase 1: Humanoid Model

Outcome:

- a simplified humanoid model exists with stable conventions

Tasks:

- define torso, hip, knee, ankle, and optionally arm joints
- keep the first version intentionally minimal
- create URDF/Xacro model
- define inertial properties and joint limits
- create a corresponding MuJoCo model

Exit criteria:

- model loads in both Gazebo and MuJoCo
- joint order and names are identical across both

## Phase 2: Gazebo + ROS 2 Integration

Outcome:

- the robot can spawn and be controlled through `ros2_control`

Tasks:

- configure controller manager
- add state broadcaster
- add a baseline joint controller
- create launch files for spawning and inspecting the robot

Exit criteria:

- robot spawns in Gazebo
- joint commands can be sent and states can be observed

## Phase 3: MuJoCo RL Environment

Outcome:

- a clean RL environment exists for the humanoid

Tasks:

- define observation vector
- define action space
- implement reset logic
- implement reward terms for posture, balance, velocity tracking, and energy regularization
- implement episode termination

Exit criteria:

- environment steps deterministically
- rollouts can be visualized
- reward terms are inspectable

## Phase 4: Standing Baseline

Outcome:

- policy can stand reliably from reset states

Tasks:

- train PPO on standing task
- stabilize reset distributions
- tune action scaling and reward weights

Exit criteria:

- policy reliably maintains balance over long horizons

## Phase 5: Walking Baseline

Outcome:

- policy tracks low-speed commanded locomotion

Tasks:

- keep forward velocity and yaw-rate commands in the shared observation contract
- extend rewards and reset behavior for forward progress, gait stability, and low-speed command tracking
- train with a bounded command curriculum before widening the sampled command range
- evaluate the best checkpoint across multiple fixed walking commands with explicit pass/fail thresholds

Exit criteria:

- policy walks stably at several commanded speeds with repeatable success-rate, fall-rate, horizon, and command-tracking metrics
- cross-simulator playback can remain deferred until MuJoCo walking metrics are consistently passing

## Phase 6: Running Extension

Outcome:

- policy reaches dynamic locomotion beyond walking

Tasks:

- expand target speed ranges
- retune rewards to avoid shuffling and collapse
- add curriculum from walk to run

Exit criteria:

- policy achieves sustained running behavior in MuJoCo

## Phase 7: ROS 2 Policy Runtime

Outcome:

- trained policy can be executed from ROS 2

Tasks:

- export or load trained policy weights
- implement a ROS 2 inference node
- map robot state into the policy observation format
- publish actions into controller command interfaces

Exit criteria:

- a trained policy can drive the simulated robot through ROS 2

## Phase 8: Cross-Simulator Validation

Outcome:

- behavior is replayed and evaluated in Gazebo

Tasks:

- compare observation fidelity across simulators
- tune controller gains and scaling
- identify mismatch between MuJoCo training assumptions and Gazebo execution

Exit criteria:

- locomotion policy runs in Gazebo with acceptable degradation

## Initial Technical Decisions

Recommended initial choices:

- `ROS 2 distro`: Jazzy
- `RL algorithm`: PPO
- `language`: Python first for RL and orchestration, C++ only where performance or ROS patterns justify it
- `action space`: target joint positions or joint deltas
- `robot scope`: lower-body dominant humanoid first, arms optional and mostly for stabilization later
- `reward strategy`: start sparse enough to understand, not so dense that debugging becomes impossible

## Risks

- contact settings and actuator assumptions may differ too much between MuJoCo and Gazebo
- reward shaping can produce unnatural but locally optimal gaits
- a full humanoid model may slow iteration compared with a reduced lower-body design
- trying to optimize for running too early can destabilize the project

## First Build Slice

The first implementation slice should be:

1. create the ROS 2 workspace and package skeletons
2. add a minimal humanoid description package
3. add Gazebo spawn and controller bringup
4. create a minimal MuJoCo model with matching joint names
5. stand-up RL environment with random actions and logging only

That gives us the minimum viable architecture before training begins.
