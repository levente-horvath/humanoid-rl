"""PPO training for the G1 walking environment.

Deliberately plain: no gait reference, no curricula, no checkpoint gating. The
policy either learns to track the commanded velocity while staying upright, or
it does not, and the evaluation reports which.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from humanoid_rl.g1.env import CommandRanges, G1WalkEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a G1 walking policy.")
    parser.add_argument("--total-timesteps", type=int, default=15_000_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument(
        "--vec-env",
        choices=("dummy", "subproc"),
        default="subproc",
        help=(
            "Subprocess vectorization measured roughly twice the throughput of "
            "in-process stepping here (4700 vs 2600 fps at eight envs). Use "
            "dummy for debugging, where a single process is easier to inspect."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--episode-steps", type=int, default=1_000)
    parser.add_argument("--command-x-min", type=float, default=0.3)
    parser.add_argument("--command-x-max", type=float, default=0.7)
    parser.add_argument("--yaw-rate", type=float, default=0.0)
    parser.add_argument("--push-velocity-scale", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--n-steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2_048)
    parser.add_argument("--n-epochs", type=int, default=5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--log-std-init", type=float, default=-1.0)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--model-out", type=Path, default=Path("artifacts/g1_walk"))
    parser.add_argument("--summary-json", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    return parser.parse_args()


def make_env_factory(args: argparse.Namespace, rank: int):
    def _init() -> Monitor:
        env = G1WalkEnv(
            max_episode_steps=args.episode_steps,
            push_velocity_scale=args.push_velocity_scale,
            command_ranges=CommandRanges(
                linear_x=(args.command_x_min, args.command_x_max),
                yaw_rate=(-args.yaw_rate, args.yaw_rate),
            ),
        )
        env.reset(seed=args.seed + rank)
        return Monitor(env)

    return _init


def evaluate(model: PPO, normalizer: VecNormalize, args: argparse.Namespace) -> dict:
    """Report velocity tracking and survival, the only two things that matter."""
    episodes = []
    for index in range(args.eval_episodes):
        env = G1WalkEnv(max_episode_steps=args.episode_steps)
        command = np.array(
            [0.5 * (args.command_x_min + args.command_x_max), 0.0, 0.0], dtype=np.float64
        )
        observation, _ = env.reset(seed=10_000 + index, options={"command": command})
        errors: list[float] = []
        velocities: list[float] = []
        steps = 0
        terminated = False
        while True:
            normalized = normalizer.normalize_obs(observation.reshape(1, -1))
            action, _ = model.predict(normalized, deterministic=True)
            observation, _, terminated, truncated, info = env.step(action[0])
            errors.append(info["velocity_error"])
            velocities.append(info["forward_velocity"])
            steps = info["step_count"]
            if terminated or truncated:
                break
        episodes.append(
            {
                "steps": steps,
                "survived": not terminated,
                "distance": info["x_position"],
                "mean_velocity": float(np.mean(velocities)),
                "mean_velocity_error": float(np.mean(errors)),
            }
        )
        env.close()

    survived = [episode for episode in episodes if episode["survived"]]
    return {
        "episodes": len(episodes),
        "command_x": float(command[0]),
        "survival_rate": len(survived) / len(episodes),
        "mean_steps": float(np.mean([e["steps"] for e in episodes])),
        "mean_velocity": float(np.mean([e["mean_velocity"] for e in episodes])),
        "mean_velocity_error": float(np.mean([e["mean_velocity_error"] for e in episodes])),
        "mean_distance": float(np.mean([e["distance"] for e in episodes])),
        "episodes_data": episodes,
    }


def main() -> None:
    args = parse_args()
    # One physics process per core. Letting torch also spawn threads inside each
    # worker oversubscribes the machine and costs more than the parallelism wins.
    if args.num_envs > 1:
        torch.set_num_threads(1)
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    vec_class = (
        SubprocVecEnv if args.vec_env == "subproc" and args.num_envs > 1 else DummyVecEnv
    )
    venv = vec_class([make_env_factory(args, rank) for rank in range(args.num_envs)])
    venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0)

    if args.resume_from is not None:
        model = PPO.load(str(args.resume_from), env=venv)
    else:
        model = PPO(
            "MlpPolicy",
            venv,
            learning_rate=args.learning_rate,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=args.n_epochs,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            ent_coef=args.ent_coef,
            clip_range=0.2,
            policy_kwargs={
                "net_arch": {"pi": [256, 256], "vf": [256, 256]},
                "log_std_init": args.log_std_init,
            },
            seed=args.seed,
            verbose=1,
        )

    model.learn(total_timesteps=args.total_timesteps, progress_bar=False)
    model.save(str(args.model_out))
    venv.save(str(args.model_out.with_name(args.model_out.name + "_vecnormalize.pkl")))

    summary = evaluate(model, venv, args)
    venv.close()
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes_data"}, indent=2))
    if args.summary_json is not None:
        args.summary_json.write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
