# humanoid_gazebo

Owns Gazebo launch files, worlds, and simulator-specific integration.

Current contents:

- `worlds/empty.world.sdf`: minimal flat-ground world
- `launch/sim.launch.py`: Gazebo Harmonic bringup for the humanoid
- bridged `/imu` topic from the torso IMU sensor in Gazebo
