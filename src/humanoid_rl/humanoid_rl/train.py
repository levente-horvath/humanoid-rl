import argparse
import json
from pathlib import Path

import numpy as np

from humanoid_rl.env import HumanoidStandEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a deterministic MuJoCo rollout smoke test for the humanoid env."
    )
    parser.add_argument("--steps", type=int, default=500, help="Number of env steps to run.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reset and actions.")
    parser.add_argument(
        "--command-x",
        type=float,
        default=0.0,
        help="Target forward velocity command in m/s.",
    )
    parser.add_argument(
        "--command-yaw",
        type=float,
        default=0.0,
        help="Target yaw rate command in rad/s.",
    )
    parser.add_argument(
        "--sample-command",
        action="store_true",
        help="Sample the commanded forward velocity and yaw rate from the env ranges.",
    )
    parser.add_argument(
        "--policy",
        choices=("random", "zero"),
        default="random",
        help="Action source used during the rollout.",
    )
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable passive MuJoCo viewer rendering during the rollout.",
    )
    parser.add_argument(
        "--hold-open",
        action="store_true",
        help="Keep the MuJoCo viewer open after the rollout ends.",
    )
    parser.add_argument(
        "--hold-at-reset",
        action="store_true",
        help="Render the reset pose and wait before taking any rollout steps.",
    )
    parser.add_argument(
        "--clean-reset",
        action="store_true",
        help="Disable reset pose noise, base tilt noise, and push velocity noise.",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.15,
        help="Scale applied to uniformly sampled actions in [-1, 1].",
    )
    parser.add_argument("--disturbance-force-scale", type=float, default=0.0)
    parser.add_argument("--disturbance-interval-steps", type=int, default=0)
    parser.add_argument("--disturbance-duration-steps", type=int, default=1)
    parser.add_argument(
        "--dump-final-observation",
        type=Path,
        default=None,
        help="Optional JSON file path for the final observation vector.",
    )
    parser.add_argument(
        "--trace-json",
        type=Path,
        default=None,
        help="Optional JSON file path for per-step rollout diagnostics.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    env = HumanoidStandEnv(
        render_mode="human" if args.render else None,
        disturbance_force_scale=args.disturbance_force_scale,
        disturbance_interval_steps=args.disturbance_interval_steps,
        disturbance_duration_steps=args.disturbance_duration_steps,
    )
    reset_options = {
        "sample_command": args.sample_command,
        "command": np.array([args.command_x, args.command_yaw], dtype=np.float64),
    }
    if args.sample_command:
        reset_options.pop("command")
    if args.clean_reset:
        reset_options.update(
            {
                "reset_noise_scale": 0.0,
                "base_xy_noise_scale": 0.0,
                "base_tilt_noise_scale": 0.0,
                "push_velocity_scale": 0.0,
            }
        )

    observation, info = env.reset(seed=args.seed, options=reset_options)
    initial_info = info

    if args.render and args.hold_at_reset:
        env.render()
        print("Reset pose rendered. Close the MuJoCo viewer window or press Ctrl-C to continue.")
        try:
            env.hold_viewer_open()
        except KeyboardInterrupt:
            pass

    total_reward = 0.0
    final_reward_terms = info["reward_terms"]
    trace: list[dict[str, object]] = []

    for _ in range(args.steps):
        if args.policy == "random":
            action = env.np_random.uniform(-1.0, 1.0, size=env.action_space.shape)
            action *= args.action_scale
        else:
            action = np.zeros(env.action_space.shape, dtype=np.float64)

        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        final_reward_terms = info["reward_terms"]
        trace.append(
            {
                "step": info["step_count"],
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "torso_height": info["torso_height"],
                "upright_cosine": info["upright_cosine"],
                "base_linear_velocity": info["base_linear_velocity"],
                "yaw_rate": info["yaw_rate"],
                "command": info["command"],
                "foot_contacts": info["foot_contacts"],
                "reward_terms": info["reward_terms"],
                "disturbance_count": info["disturbance_count"],
                "applied_disturbance_force": info["applied_disturbance_force"],
            }
        )

        if terminated or truncated:
            break

    if args.render and args.hold_open:
        print("Rollout finished. Close the MuJoCo viewer window or press Ctrl-C to exit.")
        try:
            env.hold_viewer_open()
        except KeyboardInterrupt:
            pass

    env.close()

    if args.dump_final_observation is not None:
        args.dump_final_observation.write_text(json.dumps(observation.tolist(), indent=2))
    if args.trace_json is not None:
        args.trace_json.write_text(json.dumps(trace, indent=2))

    print(f"steps_executed={info['step_count']}")
    print(f"terminated={info['terminated']}")
    print(f"truncated={info['truncated']}")
    print(f"policy={args.policy}")
    print(f"initial_command={json.dumps(initial_info['command'])}")
    print(f"initial_torso_height={initial_info['torso_height']:.4f}")
    print(f"initial_upright_cosine={initial_info['upright_cosine']:.4f}")
    print(f"initial_foot_contacts={json.dumps(initial_info['foot_contacts'])}")
    print(f"command={json.dumps(info['command'])}")
    print(f"foot_contacts={json.dumps(info['foot_contacts'])}")
    print(f"total_reward={total_reward:.4f}")
    print(f"torso_height={info['torso_height']:.4f}")
    print(f"upright_cosine={info['upright_cosine']:.4f}")
    print(f"disturbance_count={info['disturbance_count']}")
    print(f"reward_terms={json.dumps(final_reward_terms, sort_keys=True)}")


if __name__ == "__main__":
    main()
