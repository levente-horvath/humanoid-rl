# humanoid_bringup

Owns top-level launch entry points that compose the project packages.

Current contents:

- `launch/sim.launch.py`: top-level entry point for Gazebo simulation bringup
- `launch/sim_with_policy.launch.py`: Gazebo simulation plus the policy runtime
- `launch/inspect.launch.py`: Gazebo simulation plus RViz inspection
- `scripts/send_stand_pose.py`: example trajectory command publisher for the humanoid

The `sim_with_policy.launch.py` flow exposes `/humanoid_policy/status` and `/humanoid_policy/observation`, accepts `/humanoid_policy/cmd_vel`, and can run either the scripted standing policy or a learned PPO checkpoint:

```bash
ros2 launch humanoid_bringup sim_with_policy.launch.py policy_mode:=learned policy_model_path:=/abs/path/to/model.zip
```

Or point it at the selected-checkpoint manifest directly:

```bash
ros2 launch humanoid_bringup sim_with_policy.launch.py policy_mode:=learned policy_manifest_path:=/abs/path/to/best_checkpoint.json
```

Or with the repo helper:

```bash
./scripts/run_sim_with_policy.sh policy_mode:=learned policy_model_path:=/abs/path/to/model.zip
./scripts/run_best_checkpoint_in_gazebo.sh --best-json artifacts/locomotion_baseline/best_checkpoint.json
```

For walking playback in Gazebo, also publish a fixed command so the learned policy does not stay at the default zero command:

```bash
./scripts/run_sim_with_policy.sh \
  policy_mode:=learned \
  policy_manifest_path:=/abs/path/to/best_checkpoint.json \
  publish_command:=true \
  command_x:=0.15 \
  command_yaw:=0.0
./scripts/run_walking_best_checkpoint_in_gazebo.sh --command-x 0.15 --command-yaw 0.0
```

Repo helpers:

- `scripts/source_env.sh`: source ROS Jazzy, the local workspace overlay, and `.venv` if it exists
- `scripts/verify_stack.sh`: check that the workspace overlay and baseline RL Python modules resolve correctly

Remaining playback risks:

- MuJoCo applies position targets through its actuator model at the simulation step rate, while Gazebo playback currently sends `JointTrajectory` points at `50 Hz` with a `40 ms` horizon into `joint_trajectory_controller`. That controller/interpolation layer can change closed-loop stability even when the observation and action ordering matches.
- MuJoCo evaluates fixed per-episode commands, while Gazebo accepts live `/humanoid_policy/cmd_vel` updates at runtime. Large step changes in commanded velocity were not part of the training distribution and can destabilize an otherwise valid walking checkpoint.
- The runtime policy depends on `/joint_states` velocities and the bridged `/imu` orientation/angular velocity. Any simulator-side latency, filtering, or frame-convention mismatch there will directly perturb the 37-float policy observation.
