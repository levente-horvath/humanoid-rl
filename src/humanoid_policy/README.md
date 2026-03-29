# humanoid_policy

Owns ROS 2 policy loading, observation adaptation, and runtime inference.

Current contents:

- `humanoid_policy/policy_node.py`: minimal standing-policy runtime that waits for `/joint_states` and `/imu`, then publishes a standing trajectory command
