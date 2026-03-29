# humanoid_policy

Owns ROS 2 policy loading, observation adaptation, and runtime inference.

Current contents:

- `humanoid_policy/policy_node.py`: minimal standing-policy runtime that waits for `/joint_states` and `/imu`, accepts `cmd_vel`, and publishes a standing trajectory command

Runtime command input:

- `/humanoid_policy/cmd_vel`: `geometry_msgs/msg/Twist` command source, where `linear.x` and `angular.z` are appended to the published observation snapshot

Runtime topics:

- `/humanoid_policy/status`: current runtime readiness state such as waiting for observations or active
- `/humanoid_policy/observation`: flattened observation vector with ordered joint positions, joint velocities, commanded forward velocity, commanded yaw rate, IMU orientation, angular velocity, and linear acceleration
