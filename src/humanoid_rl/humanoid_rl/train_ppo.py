import argparse
import json
from pathlib import Path

import numpy as np

from humanoid_rl.evaluate_policy import summarize_episodes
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
        "--clean-reset",
        action="store_true",
        help="Disable reset noise and push velocities for the first standing baseline.",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.25,
        help="Scale applied to policy actions before converting them to joint targets.",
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
        "--log-std-init",
        type=float,
        default=-2.0,
        help="Initial log standard deviation for PPO's Gaussian action distribution.",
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


def _make_env(
    *,
    command_x: float,
    command_yaw: float,
    sample_command: bool,
    clean_reset: bool,
    action_scale: float,
) -> HumanoidStandEnv:
    env_kwargs = {"action_scale": action_scale}
    if clean_reset:
        env_kwargs.update(
            {
                "reset_noise_scale": 0.0,
                "base_xy_noise_scale": 0.0,
                "base_tilt_noise_scale": 0.0,
                "push_velocity_scale": 0.0,
            }
        )
    env = HumanoidStandEnv(**env_kwargs)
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
    clean_reset: bool,
    action_scale: float,
    max_steps: int,
    episodes: int,
    seed: int,
    model_path: Path,
) -> dict[str, object]:
    episode_metrics: list[dict[str, object]] = []
    for episode_index in range(episodes):
        env_kwargs = {
            "max_episode_steps": max_steps,
            "action_scale": action_scale,
        }
        if clean_reset:
            env_kwargs.update(
                {
                    "reset_noise_scale": 0.0,
                    "base_xy_noise_scale": 0.0,
                    "base_tilt_noise_scale": 0.0,
                    "push_velocity_scale": 0.0,
                }
            )
        env = HumanoidStandEnv(**env_kwargs)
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
                "forward_distance": info["forward_distance"],
                "lateral_displacement": info["lateral_displacement"],
                "mean_forward_velocity": info["mean_forward_velocity"],
                "mean_abs_velocity_error": info["mean_abs_velocity_error"],
                "mean_abs_yaw_rate_error": info["mean_abs_yaw_rate_error"],
            }
        )
        env.close()

    return summarize_episodes(
        episode_metrics,
        model_path=model_path.with_suffix(".zip"),
        deterministic=True,
        sample_command=sample_command,
        clean_reset=clean_reset,
        action_scale=action_scale,
        max_steps=max_steps,
    )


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
            clean_reset=args.clean_reset,
            action_scale=args.action_scale,
        )
    )

    policy_kwargs = {
        "net_arch": {
            "pi": [args.policy_hidden_size, args.policy_hidden_size],
            "vf": [args.policy_hidden_size, args.policy_hidden_size],
        },
        "log_std_init": args.log_std_init,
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
    )
    model.save(str(args.model_out))
    train_env.close()

    rollout_env = _make_env(
        command_x=args.command_x,
        command_yaw=args.command_yaw,
        sample_command=args.sample_command,
        clean_reset=args.clean_reset,
        action_scale=args.action_scale,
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
        clean_reset=args.clean_reset,
        action_scale=args.action_scale,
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
        "eval_episodes": args.eval_episodes,
        "clean_reset": args.clean_reset,
        "action_scale": args.action_scale,
        "log_std_init": args.log_std_init,
        "evaluation": evaluation_summary,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
