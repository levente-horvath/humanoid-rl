import argparse
import json
from pathlib import Path

import numpy as np

from humanoid_rl.env import HumanoidStandEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a minimal PPO policy against the MuJoCo humanoid env."
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=2_048,
        help="Total PPO environment steps to train for.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed used for PPO and evaluation.",
    )
    parser.add_argument(
        "--command-x",
        type=float,
        default=0.0,
        help="Fixed forward velocity command for training and evaluation.",
    )
    parser.add_argument(
        "--command-yaw",
        type=float,
        default=0.0,
        help="Fixed yaw-rate command for training and evaluation.",
    )
    parser.add_argument(
        "--sample-command",
        action="store_true",
        help="Randomize the command at each environment reset during training and evaluation.",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=Path("artifacts/ppo_humanoid_stand"),
        help="Path prefix where the trained PPO model will be saved.",
    )
    parser.add_argument(
        "--rollout-steps",
        type=int,
        default=200,
        help="Number of deterministic evaluation steps after training.",
    )
    parser.add_argument(
        "--policy-hidden-size",
        type=int,
        default=64,
        help="Hidden layer width for the PPO MLP policy.",
    )
    return parser.parse_args()


def _make_env(*, command_x: float, command_yaw: float, sample_command: bool) -> HumanoidStandEnv:
    env = HumanoidStandEnv()
    reset_options = {"sample_command": sample_command}
    if not sample_command:
        reset_options["command"] = np.array([command_x, command_yaw], dtype=np.float64)
    env.reset(options=reset_options)
    return env


def main() -> None:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 and torch are required. Install them in .venv before running PPO training."
        ) from exc

    args = parse_args()
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    train_env = Monitor(
        _make_env(
            command_x=args.command_x,
            command_yaw=args.command_yaw,
            sample_command=args.sample_command,
        )
    )

    policy_kwargs = {
        "net_arch": {
            "pi": [args.policy_hidden_size, args.policy_hidden_size],
            "vf": [args.policy_hidden_size, args.policy_hidden_size],
        }
    }
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        verbose=1,
        seed=args.seed,
        n_steps=256,
        batch_size=64,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        policy_kwargs=policy_kwargs,
    )
    model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
    model.save(str(args.model_out))

    eval_env = _make_env(
        command_x=args.command_x,
        command_yaw=args.command_yaw,
        sample_command=args.sample_command,
    )
    observation, info = eval_env.reset(seed=args.seed)

    total_reward = 0.0
    steps_executed = 0
    for _ in range(args.rollout_steps):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = eval_env.step(action)
        total_reward += reward
        steps_executed = info["step_count"]
        if terminated or truncated:
            break

    eval_env.close()
    train_env.close()

    summary = {
        "model_path": str(args.model_out),
        "total_timesteps": args.total_timesteps,
        "steps_executed": steps_executed,
        "terminated": info["terminated"],
        "truncated": info["truncated"],
        "command": info["command"],
        "foot_contacts": info["foot_contacts"],
        "total_reward": total_reward,
        "reward_terms": info["reward_terms"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
