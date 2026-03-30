# humanoid_policy

Owns ROS 2 policy loading, observation adaptation, and runtime inference.

Current contents:

- `humanoid_policy/policy_node.py`: ROS 2 runtime that can either publish the scripted standing pose or load a PPO checkpoint and publish learned joint targets

Runtime command input:

- `/humanoid_policy/cmd_vel`: `geometry_msgs/msg/Twist` command source, where `linear.x` and `angular.z` are appended to the published observation snapshot

Runtime modes:

- `policy_mode=scripted`: publish the nominal standing pose
- `policy_mode=learned`: load `policy_model_path` as a Stable-Baselines3 PPO checkpoint and run inference from live joint state and IMU data

Learned checkpoints must match the current observation contract. Older checkpoints trained with foot-contact placeholders need to be retrained.

Runtime topics:

- `/humanoid_policy/status`: current runtime readiness state such as waiting for observations or active
- `/humanoid_policy/observation`: flattened policy input with ordered joint positions, joint velocities, base quaternion, base angular velocity, and command inputs
