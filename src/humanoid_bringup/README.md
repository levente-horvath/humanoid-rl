# humanoid_bringup

Owns top-level launch entry points that compose the project packages.

Current contents:

- `launch/sim.launch.py`: top-level entry point for Gazebo simulation bringup
- `launch/sim_with_policy.launch.py`: Gazebo simulation plus the standing policy runtime
- `launch/inspect.launch.py`: Gazebo simulation plus RViz inspection
- `scripts/send_stand_pose.py`: example trajectory command publisher for the humanoid

The `sim_with_policy.launch.py` flow also exposes `/humanoid_policy/status` and `/humanoid_policy/observation` for runtime inspection, and accepts `/humanoid_policy/cmd_vel` as the runtime command input.
