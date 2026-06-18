import argparse
import json
from pathlib import Path
import time
import warnings

import numpy as np

from humanoid_rl.env import HumanoidStandEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play a PPO checkpoint in the MuJoCo viewer."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to a Stable-Baselines3 PPO checkpoint .zip file.",
    )
    parser.add_argument("--steps", type=int, default=1_000, help="Maximum playback steps.")
    parser.add_argument("--seed", type=int, default=0, help="Reset seed.")
    parser.add_argument(
        "--command-x",
        type=float,
        default=0.0,
        help="Fixed forward velocity command.",
    )
    parser.add_argument(
        "--command-yaw",
        type=float,
        default=0.0,
        help="Fixed yaw-rate command.",
    )
    parser.add_argument(
        "--sample-command",
        action="store_true",
        help="Sample the command at reset instead of using a fixed command.",
    )
    parser.add_argument(
        "--clean-reset",
        action="store_true",
        help="Disable reset noise and push velocities during playback.",
    )
    parser.add_argument("--reset-noise-scale", type=float, default=None)
    parser.add_argument("--base-xy-noise-scale", type=float, default=None)
    parser.add_argument("--base-tilt-noise-scale", type=float, default=None)
    parser.add_argument("--push-velocity-scale", type=float, default=None)
    parser.add_argument("--disturbance-force-scale", type=float, default=0.0)
    parser.add_argument("--disturbance-start-step", type=int, default=None)
    parser.add_argument("--disturbance-interval-steps", type=int, default=0)
    parser.add_argument("--disturbance-duration-steps", type=int, default=1)
    parser.add_argument(
        "--action-mode",
        choices=("joint", "structured", "recovery"),
        default="joint",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.25,
        help="Scale applied to policy actions before converting them to joint targets.",
    )
    parser.add_argument("--sagittal-action-ratio", type=float, default=1.0)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample stochastic policy actions instead of deterministic actions.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Run as fast as the viewer can sync instead of sleeping between frames.",
    )
    parser.add_argument(
        "--hold-open",
        action="store_true",
        help="Keep the MuJoCo viewer open after playback ends.",
    )
    return parser.parse_args()


def main() -> None:
    warnings.filterwarnings(
        "ignore",
        message="Unable to import Axes3D.*",
        category=UserWarning,
    )
    from stable_baselines3 import PPO

    args = parse_args()
    if not args.model_path.exists():
        raise SystemExit(f"Checkpoint not found: {args.model_path}")

    model = PPO.load(str(args.model_path))
    env_kwargs = {
        "render_mode": "human",
        "max_episode_steps": args.steps,
        "action_mode": args.action_mode,
        "action_scale": args.action_scale,
        "sagittal_action_ratio": args.sagittal_action_ratio,
        "disturbance_force_scale": args.disturbance_force_scale,
        "disturbance_start_step": args.disturbance_start_step,
        "disturbance_interval_steps": args.disturbance_interval_steps,
        "disturbance_duration_steps": args.disturbance_duration_steps,
    }
    if args.clean_reset:
        env_kwargs.update(
            {
                "reset_noise_scale": 0.0,
                "base_xy_noise_scale": 0.0,
                "base_tilt_noise_scale": 0.0,
                "push_velocity_scale": 0.0,
            }
        )
    if args.reset_noise_scale is not None:
        env_kwargs["reset_noise_scale"] = args.reset_noise_scale
    if args.base_xy_noise_scale is not None:
        env_kwargs["base_xy_noise_scale"] = args.base_xy_noise_scale
    if args.base_tilt_noise_scale is not None:
        env_kwargs["base_tilt_noise_scale"] = args.base_tilt_noise_scale
    if args.push_velocity_scale is not None:
        env_kwargs["push_velocity_scale"] = args.push_velocity_scale
    env = HumanoidStandEnv(**env_kwargs)
    reset_options: dict[str, object] = {"sample_command": args.sample_command}
    if not args.sample_command:
        reset_options["command"] = np.array([args.command_x, args.command_yaw], dtype=np.float64)

    observation, info = env.reset(seed=args.seed, options=reset_options)
    total_reward = 0.0
    frame_delay = 1.0 / float(env.metadata["render_fps"])

    for _ in range(args.steps):
        action, _ = model.predict(observation, deterministic=not args.stochastic)
        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if not args.no_realtime:
            time.sleep(frame_delay)
        if terminated or truncated:
            break

    if args.hold_open:
        print("Playback finished. Close the MuJoCo viewer window or press Ctrl-C to exit.")
        try:
            env.hold_viewer_open()
        except KeyboardInterrupt:
            pass

    env.close()

    print(f"steps_executed={info['step_count']}")
    print(f"terminated={info['terminated']}")
    print(f"truncated={info['truncated']}")
    print(f"command={json.dumps(info['command'])}")
    print(f"total_reward={total_reward:.4f}")
    print(f"torso_height={info['torso_height']:.4f}")
    print(f"upright_cosine={info['upright_cosine']:.4f}")
    print(f"disturbance_count={info['disturbance_count']}")


if __name__ == "__main__":
    main()
