# humanoid_gazebo

Owns Gazebo launch files, worlds, and simulator-specific integration.

Current contents:

- `worlds/empty.world.sdf`: minimal flat-ground world
- `launch/sim.launch.py`: Gazebo Harmonic bringup for the humanoid
- bridged `/clock` topic from Gazebo into ROS 2 for sim-time consumers
- bridged `/imu` topic from the torso IMU sensor in Gazebo
