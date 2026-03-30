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
    parser.add_argument(
        "--base-xy-noise-scale",
        type=float,
        default=0.01,
        help="Base XY reset noise used for training and evaluation.",
    )
    parser.add_argument(
        "--base-tilt-noise-scale",
        type=float,
        default=0.08,
        help="Base roll/pitch reset noise used for training and evaluation.",
    )
    parser.add_argument(
        "--push-velocity-scale",
        type=float,
        default=0.08,
        help="Reset push velocity scale used for training and evaluation.",
    )
    parser.add_argument(
        "--curriculum",
        action="store_true",
        help="Start training from an easier reset distribution, then switch to the configured difficulty.",
    )
    parser.add_argument(
        "--curriculum-switch-fraction",
        type=float,
        default=0.5,
        help="Fraction of total timesteps after which the curriculum switches to full difficulty.",
    )
    parser.add_argument(
        "--easy-base-xy-noise-scale",
        type=float,
        default=0.0,
        help="Base XY reset noise used before the curriculum switch.",
    )
    parser.add_argument(
        "--easy-base-tilt-noise-scale",
        type=float,
        default=0.02,
        help="Base roll/pitch reset noise used before the curriculum switch.",
    )
    parser.add_argument(
        "--easy-push-velocity-scale",
        type=float,
        default=0.0,
        help="Reset push velocity scale used before the curriculum switch.",
    )
    return parser.parse_args()


def _make_env(
    *,
    command_x: float,
    command_yaw: float,
    sample_command: bool,
    base_xy_noise_scale: float,
    base_tilt_noise_scale: float,
    push_velocity_scale: float,
) -> HumanoidStandEnv:
    env = HumanoidStandEnv(
        base_xy_noise_scale=base_xy_noise_scale,
        base_tilt_noise_scale=base_tilt_noise_scale,
        push_velocity_scale=push_velocity_scale,
    )
    reset_options = {"sample_command": sample_command}
    if not sample_command:
        reset_options["command"] = np.array([command_x, command_yaw], dtype=np.float64)
    env.reset(options=reset_options)
    return env


class StandingCurriculumCallback:
    def __init__(
        self,
        *,
        total_timesteps: int,
        switch_fraction: float,
        target_difficulty: dict[str, float],
    ) -> None:
        from stable_baselines3.common.callbacks import BaseCallback

        class _Callback(BaseCallback):
            def __init__(self, outer) -> None:
                super().__init__()
                self.outer = outer
                self.applied = False

            def _on_step(self) -> bool:
                if self.applied:
                    return True
                if self.num_timesteps < self.outer.switch_timestep:
                    return True
                self.training_env.env_method(
                    "configure_reset_distribution",
                    **self.outer.target_difficulty,
                )
                self.applied = True
                return True

        if not 0.0 < switch_fraction <= 1.0:
            raise ValueError("curriculum switch fraction must be in (0, 1]")
        self.switch_timestep = max(1, int(total_timesteps * switch_fraction))
        self.target_difficulty = target_difficulty
        self.callback = _Callback(self)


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
    if not 0.0 < args.curriculum_switch_fraction <= 1.0:
        raise SystemExit("--curriculum-switch-fraction must be in the range (0, 1].")

    train_base_xy_noise_scale = args.base_xy_noise_scale
    train_base_tilt_noise_scale = args.base_tilt_noise_scale
    train_push_velocity_scale = args.push_velocity_scale
    callback = None
    if args.curriculum:
        train_base_xy_noise_scale = args.easy_base_xy_noise_scale
        train_base_tilt_noise_scale = args.easy_base_tilt_noise_scale
        train_push_velocity_scale = args.easy_push_velocity_scale
        callback = StandingCurriculumCallback(
            total_timesteps=args.total_timesteps,
            switch_fraction=args.curriculum_switch_fraction,
            target_difficulty={
                "base_xy_noise_scale": args.base_xy_noise_scale,
                "base_tilt_noise_scale": args.base_tilt_noise_scale,
                "push_velocity_scale": args.push_velocity_scale,
            },
        ).callback

    train_env = Monitor(
        _make_env(
            command_x=args.command_x,
            command_yaw=args.command_yaw,
            sample_command=args.sample_command,
            base_xy_noise_scale=train_base_xy_noise_scale,
            base_tilt_noise_scale=train_base_tilt_noise_scale,
            push_velocity_scale=train_push_velocity_scale,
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
    model.learn(total_timesteps=args.total_timesteps, progress_bar=False, callback=callback)
    model.save(str(args.model_out))

    eval_env = _make_env(
        command_x=args.command_x,
        command_yaw=args.command_yaw,
        sample_command=args.sample_command,
        base_xy_noise_scale=args.base_xy_noise_scale,
        base_tilt_noise_scale=args.base_tilt_noise_scale,
        push_velocity_scale=args.push_velocity_scale,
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
        "reset_difficulty": info["reset_difficulty"],
        "curriculum": args.curriculum,
        "total_reward": total_reward,
        "reward_terms": info["reward_terms"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
