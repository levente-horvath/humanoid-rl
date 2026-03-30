import argparse
import json
from pathlib import Path

import numpy as np

from humanoid_rl.evaluate_policy import summarize_episodes
from humanoid_rl.env import HumanoidStandEnv
from humanoid_rl.training_experiment import checkpoint_path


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
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory where periodic PPO checkpoints will be written.",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=0,
        help="Checkpoint interval in timesteps. Disabled when set to 0.",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=5,
        help="Number of seeded episodes to run for the post-train evaluation summary.",
    )
    parser.add_argument(
        "--eval-summary-json",
        type=Path,
        default=None,
        help="Optional JSON path for the aggregated post-train evaluation summary.",
    )
    return parser.parse_args()


def _make_env(*, command_x: float, command_yaw: float, sample_command: bool) -> HumanoidStandEnv:
    env = HumanoidStandEnv()
    reset_options = {"sample_command": sample_command}
    if not sample_command:
        reset_options["command"] = np.array([command_x, command_yaw], dtype=np.float64)
    env.reset(options=reset_options)
    return env


def _evaluate_model(
    model,
    *,
    command_x: float,
    command_yaw: float,
    sample_command: bool,
    max_steps: int,
    episodes: int,
    seed: int,
    model_path: Path,
) -> dict[str, object]:
    episode_metrics: list[dict[str, object]] = []
    for episode_index in range(episodes):
        env = HumanoidStandEnv(max_episode_steps=max_steps)
        reset_options: dict[str, object] = {"sample_command": sample_command}
        if not sample_command:
            reset_options["command"] = np.array([command_x, command_yaw], dtype=np.float64)

        observation, info = env.reset(seed=seed + episode_index, options=reset_options)
        total_reward = 0.0
        terminated = False
        truncated = False
        while not terminated and not truncated:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        episode_metrics.append(
            {
                "episode_index": episode_index,
                "seed": seed + episode_index,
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

    return summarize_episodes(
        episode_metrics,
        model_path=model_path.with_suffix(".zip"),
        deterministic=True,
        sample_command=sample_command,
        max_steps=max_steps,
    )


def main() -> None:
    try:
        from stable_baselines3 import PPO
        from stable_baselines3.common.callbacks import CheckpointCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 and torch are required. Install them in .venv before running PPO training."
        ) from exc

    args = parse_args()
    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    callbacks = []
    if args.checkpoint_interval < 0:
        raise SystemExit("--checkpoint-interval must be greater than or equal to 0")
    if args.checkpoint_interval > 0:
        if args.checkpoint_dir is None:
            raise SystemExit("--checkpoint-dir is required when --checkpoint-interval is greater than 0")
        args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            CheckpointCallback(
                save_freq=args.checkpoint_interval,
                save_path=str(args.checkpoint_dir),
                name_prefix="ppo_step",
                save_replay_buffer=False,
                save_vecnormalize=False,
            )
        )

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
    model.learn(
        total_timesteps=args.total_timesteps,
        progress_bar=False,
        callback=callbacks or None,
    )
    model.save(str(args.model_out))
    train_env.close()

    rollout_env = _make_env(
        command_x=args.command_x,
        command_yaw=args.command_yaw,
        sample_command=args.sample_command,
    )
    observation, info = rollout_env.reset(seed=args.seed)
    total_reward = 0.0
    steps_executed = 0
    for _ in range(args.rollout_steps):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, info = rollout_env.step(action)
        total_reward += reward
        steps_executed = info["step_count"]
        if terminated or truncated:
            break
    rollout_env.close()

    evaluation_summary = _evaluate_model(
        model,
        command_x=args.command_x,
        command_yaw=args.command_yaw,
        sample_command=args.sample_command,
        max_steps=1_000,
        episodes=args.eval_episodes,
        seed=args.seed,
        model_path=args.model_out,
    )
    if args.eval_summary_json is not None:
        args.eval_summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.eval_summary_json.write_text(json.dumps(evaluation_summary, indent=2, sort_keys=True))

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
        "checkpoint_dir": str(args.checkpoint_dir) if args.checkpoint_dir is not None else None,
        "checkpoint_interval": args.checkpoint_interval,
        "eval_episodes": args.eval_episodes,
        "evaluation": evaluation_summary,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
