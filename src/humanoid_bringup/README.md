# humanoid_bringup

Owns top-level launch entry points that compose the project packages.

Current contents:

- `launch/sim.launch.py`: top-level entry point for Gazebo simulation bringup
- `launch/inspect.launch.py`: Gazebo simulation plus RViz inspection
- `scripts/send_stand_pose.py`: example trajectory command publisher for the humanoid
