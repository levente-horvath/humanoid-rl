import argparse
import json
from pathlib import Path
from typing import Iterable

from humanoid_rl.evaluate_policy import evaluate_model_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate and rank PPO checkpoints in a directory."
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        required=True,
        help="Directory containing PPO checkpoint .zip files.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=5,
        help="Number of seeded episodes to run per checkpoint.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed used for each checkpoint evaluation.",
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
        help="Randomize the command at reset instead of using a fixed command.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1_000,
        help="Maximum env steps per episode.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic inference instead of deterministic policy evaluation.",
    )
    parser.add_argument(
        "--ranking-json",
        type=Path,
        default=None,
        help="Optional JSON path for the full ranked checkpoint list.",
    )
    parser.add_argument(
        "--best-json",
        type=Path,
        default=None,
        help="Optional JSON path for the best checkpoint summary.",
    )
    return parser.parse_args()


def rank_key(summary: dict[str, object]) -> tuple[float, float, float, float]:
    return (
        -float(summary["success_rate"]),
        float(summary["fall_rate"]),
        -float(summary["mean_steps_executed"]),
        -float(summary["mean_total_reward"]),
    )


def select_best_checkpoint(rankings: Iterable[dict[str, object]]) -> dict[str, object]:
    rankings = list(rankings)
    if not rankings:
        raise ValueError("rankings must not be empty")
    return min(rankings, key=rank_key)


def main() -> None:
    args = parse_args()
    if not args.checkpoint_dir.is_dir():
        raise SystemExit(f"Checkpoint directory not found: {args.checkpoint_dir}")

    checkpoint_paths = sorted(args.checkpoint_dir.glob("*.zip"))
    if not checkpoint_paths:
        raise SystemExit(f"No checkpoint .zip files found in {args.checkpoint_dir}")

    rankings: list[dict[str, object]] = []
    for checkpoint_path in checkpoint_paths:
        summary = evaluate_model_path(
            model_path=checkpoint_path,
            episodes=args.episodes,
            seed=args.seed,
            command_x=args.command_x,
            command_yaw=args.command_yaw,
            sample_command=args.sample_command,
            max_steps=args.max_steps,
            deterministic=not args.stochastic,
        )
        rankings.append(summary)

    rankings.sort(key=rank_key)
    best = select_best_checkpoint(rankings)

    payload = {
        "checkpoint_dir": str(args.checkpoint_dir),
        "episodes": args.episodes,
        "seed": args.seed,
        "ranked_checkpoints": rankings,
        "best_checkpoint": best,
    }

    if args.ranking_json is not None:
        args.ranking_json.parent.mkdir(parents=True, exist_ok=True)
        args.ranking_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    if args.best_json is not None:
        args.best_json.parent.mkdir(parents=True, exist_ok=True)
        args.best_json.write_text(json.dumps(best, indent=2, sort_keys=True))

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
