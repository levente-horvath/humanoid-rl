import argparse
import json
from pathlib import Path
import warnings

import numpy as np

from humanoid_rl.env import HumanoidStandEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a PPO checkpoint against the MuJoCo humanoid env."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to a Stable-Baselines3 PPO checkpoint .zip file.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of seeded evaluation episodes to run.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed. Episode i runs with seed + i.",
    )
    parser.add_argument(
        "--command-x",
        type=float,
        default=0.0,
        help="Fixed forward velocity command used when --sample-command is not set.",
    )
    parser.add_argument(
        "--command-yaw",
        type=float,
        default=0.0,
        help="Fixed yaw-rate command used when --sample-command is not set.",
    )
    parser.add_argument(
        "--sample-command",
        action="store_true",
        help="Randomize the command at each reset instead of using a fixed command.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1_000,
        help="Maximum environment steps per evaluation episode.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy sampling instead of deterministic inference.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON path for the aggregated summary.",
    )
    parser.add_argument(
        "--episodes-json",
        type=Path,
        default=None,
        help="Optional JSON path for the per-episode metrics.",
    )
    return parser.parse_args()


def summarize_episodes(
    episodes: list[dict[str, object]],
    *,
    model_path: Path,
    deterministic: bool,
    sample_command: bool,
    max_steps: int,
) -> dict[str, object]:
    if not episodes:
        raise ValueError("episodes must not be empty")

    total_rewards = [float(episode["total_reward"]) for episode in episodes]
    steps = [int(episode["steps_executed"]) for episode in episodes]
    final_heights = [float(episode["final_torso_height"]) for episode in episodes]
    final_upright = [float(episode["final_upright_cosine"]) for episode in episodes]
    falls = [bool(episode["terminated"]) for episode in episodes]
    successes = [bool(episode["truncated"]) and not bool(episode["terminated"]) for episode in episodes]

    return {
        "model_path": str(model_path),
        "episodes": len(episodes),
        "deterministic": deterministic,
        "sample_command": sample_command,
        "max_steps": max_steps,
        "mean_total_reward": float(np.mean(total_rewards)),
        "min_total_reward": float(np.min(total_rewards)),
        "max_total_reward": float(np.max(total_rewards)),
        "mean_steps_executed": float(np.mean(steps)),
        "mean_final_torso_height": float(np.mean(final_heights)),
        "mean_final_upright_cosine": float(np.mean(final_upright)),
        "fall_rate": float(np.mean(falls)),
        "success_rate": float(np.mean(successes)),
        "episodes_data": episodes,
    }


def _make_reset_options(args: argparse.Namespace) -> dict[str, object]:
    reset_options: dict[str, object] = {"sample_command": args.sample_command}
    if not args.sample_command:
        reset_options["command"] = np.array([args.command_x, args.command_yaw], dtype=np.float64)
    return reset_options


def main() -> None:
    try:
        warnings.filterwarnings(
            "ignore",
            message="Unable to import Axes3D.*",
            category=UserWarning,
        )
        from stable_baselines3 import PPO
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 and torch are required. Install them in .venv before running policy evaluation."
        ) from exc

    args = parse_args()
    if not args.model_path.exists():
        raise SystemExit(f"Checkpoint not found: {args.model_path}")

    model = PPO.load(str(args.model_path))
    episodes: list[dict[str, object]] = []
    reset_options = _make_reset_options(args)

    for episode_index in range(args.episodes):
        env = HumanoidStandEnv(max_episode_steps=args.max_steps)
        observation, info = env.reset(seed=args.seed + episode_index, options=reset_options)

        total_reward = 0.0
        terminated = False
        truncated = False

        while not terminated and not truncated:
            action, _ = model.predict(observation, deterministic=not args.stochastic)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        episodes.append(
            {
                "episode_index": episode_index,
                "seed": args.seed + episode_index,
                "steps_executed": info["step_count"],
                "terminated": info["terminated"],
                "truncated": info["truncated"],
                "total_reward": total_reward,
                "final_torso_height": info["torso_height"],
                "final_upright_cosine": info["upright_cosine"],
                "command": info["command"],
                "foot_contacts": info["foot_contacts"],
                "reward_terms": info["reward_terms"],
            }
        )
        env.close()

    summary = summarize_episodes(
        episodes,
        model_path=args.model_path,
        deterministic=not args.stochastic,
        sample_command=args.sample_command,
        max_steps=args.max_steps,
    )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    if args.episodes_json is not None:
        args.episodes_json.parent.mkdir(parents=True, exist_ok=True)
        args.episodes_json.write_text(json.dumps(episodes, indent=2, sort_keys=True))

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
