"""Play a trained G1 walking policy in the MuJoCo viewer."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from humanoid_rl.g1.env import G1WalkEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Play a G1 walking checkpoint.")
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("artifacts/g1_walk.zip"),
        help="Path to a trained PPO checkpoint.",
    )
    parser.add_argument(
        "--vecnormalize-path",
        type=Path,
        default=None,
        help=(
            "Observation normalization saved alongside the checkpoint. Defaults "
            "to <model>_vecnormalize.pkl; the policy needs it to act correctly."
        ),
    )
    parser.add_argument("--command-x", type=float, default=0.5)
    parser.add_argument("--command-y", type=float, default=0.0)
    parser.add_argument("--yaw-rate", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=2_000)
    parser.add_argument("--seed", type=int, default=500)
    parser.add_argument(
        "--physics-timestep",
        type=float,
        default=0.002,
        help="Defaults to the stock Menagerie timestep rather than the coarser training one.",
    )
    parser.add_argument("--push-velocity-scale", type=float, default=0.0)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample from the policy instead of taking the mean action.",
    )
    parser.add_argument(
        "--no-realtime",
        action="store_true",
        help="Run as fast as the viewer syncs instead of pacing to wall clock.",
    )
    parser.add_argument(
        "--hold-open",
        action="store_true",
        help="Keep the viewer open after the run ends.",
    )
    return parser.parse_args()


def resolve_vecnormalize_path(args: argparse.Namespace) -> Path:
    if args.vecnormalize_path is not None:
        return args.vecnormalize_path
    return args.model_path.with_name(args.model_path.stem + "_vecnormalize.pkl")


def main() -> None:
    args = parse_args()
    if not args.model_path.exists():
        raise SystemExit(f"Checkpoint not found: {args.model_path}")

    normalize_path = resolve_vecnormalize_path(args)
    if not normalize_path.exists():
        raise SystemExit(
            f"Observation normalization not found: {normalize_path}\n"
            "The policy was trained on normalized observations and will not walk "
            "without it. Pass --vecnormalize-path if it lives elsewhere."
        )

    model = PPO.load(str(args.model_path))
    env = G1WalkEnv(
        max_episode_steps=args.steps,
        physics_timestep=args.physics_timestep,
        push_velocity_scale=args.push_velocity_scale,
        render_mode="human",
    )
    normalizer = VecNormalize.load(
        str(normalize_path), DummyVecEnv([lambda: G1WalkEnv()])
    )

    command = np.array([args.command_x, args.command_y, args.yaw_rate], dtype=np.float64)
    observation, info = env.reset(seed=args.seed, options={"command": command})
    print(f"command {command.tolist()}  timestep {args.physics_timestep}")

    velocities: list[float] = []
    for _ in range(args.steps):
        frame_started = time.perf_counter()
        action, _ = model.predict(
            normalizer.normalize_obs(observation.reshape(1, -1)),
            deterministic=not args.stochastic,
        )
        observation, _, terminated, truncated, info = env.step(action[0])
        velocities.append(info["forward_velocity"])
        if not args.no_realtime:
            remaining = env.control_dt - (time.perf_counter() - frame_started)
            if remaining > 0:
                time.sleep(remaining)
        if terminated or truncated:
            break

    print(
        f"steps {info['step_count']}  fell {terminated}  "
        f"distance {info['x_position']:.2f} m  "
        f"mean velocity {np.mean(velocities):+.3f} m/s"
    )
    if args.hold_open:
        while env._viewer is not None and env._viewer.is_running():
            env.render()
            time.sleep(env.control_dt)
    env.close()


if __name__ == "__main__":
    main()
