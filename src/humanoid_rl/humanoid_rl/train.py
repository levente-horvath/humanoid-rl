import argparse
import json
from pathlib import Path

from humanoid_rl.env import HumanoidStandEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a deterministic MuJoCo rollout smoke test for the humanoid env."
    )
    parser.add_argument("--steps", type=int, default=500, help="Number of env steps to run.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reset and actions.")
    parser.add_argument(
        "--render",
        action="store_true",
        help="Enable passive MuJoCo viewer rendering during the rollout.",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.15,
        help="Scale applied to uniformly sampled actions in [-1, 1].",
    )
    parser.add_argument(
        "--dump-final-observation",
        type=Path,
        default=None,
        help="Optional JSON file path for the final observation vector.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    env = HumanoidStandEnv(render_mode="human" if args.render else None)
    observation, info = env.reset(seed=args.seed)

    total_reward = 0.0
    final_reward_terms = info["reward_terms"]

    for _ in range(args.steps):
        action = env.np_random.uniform(-1.0, 1.0, size=env.action_space.shape)
        action *= args.action_scale

        observation, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        final_reward_terms = info["reward_terms"]

        if terminated or truncated:
            break

    env.close()

    if args.dump_final_observation is not None:
        args.dump_final_observation.write_text(json.dumps(observation.tolist(), indent=2))

    print(f"steps_executed={info['step_count']}")
    print(f"terminated={info['terminated']}")
    print(f"truncated={info['truncated']}")
    print(f"total_reward={total_reward:.4f}")
    print(f"torso_height={info['torso_height']:.4f}")
    print(f"upright_cosine={info['upright_cosine']:.4f}")
    print(f"reward_terms={json.dumps(final_reward_terms, sort_keys=True)}")
