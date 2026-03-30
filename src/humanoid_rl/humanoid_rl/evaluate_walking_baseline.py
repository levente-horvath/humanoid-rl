import argparse
import json
from pathlib import Path

from humanoid_rl.evaluate_policy import evaluate_model_path


DEFAULT_COMMAND_SWEEP = [
    (0.0, 0.0),
    (0.1, 0.0),
    (0.2, 0.0),
    (0.15, 0.15),
    (0.15, -0.15),
]

DEFAULT_CRITERIA = {
    "min_success_rate": 0.8,
    "max_fall_rate": 0.2,
    "min_mean_steps_executed": 700.0,
    "min_tracking_success_rate": 0.7,
    "max_mean_abs_velocity_error": 0.15,
    "max_mean_abs_yaw_rate_error": 0.2,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a PPO checkpoint against the walking-baseline command sweep."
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
        default=10,
        help="Number of seeded episodes to run per command.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Base seed. Command sweep evaluations are offset from this seed.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=1_000,
        help="Maximum environment steps per evaluation episode.",
    )
    parser.add_argument(
        "--command",
        action="append",
        default=[],
        help="Command pair in the form forward_velocity,yaw_rate. Can be repeated.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON path for the aggregate walking-baseline summary.",
    )
    return parser.parse_args()


def parse_command_pair(value: str) -> tuple[float, float]:
    pieces = [piece.strip() for piece in value.split(",", maxsplit=1)]
    if len(pieces) != 2:
        raise ValueError(f"Invalid command pair: {value!r}")
    try:
        return float(pieces[0]), float(pieces[1])
    except ValueError as exc:
        raise ValueError(f"Invalid command pair: {value!r}") from exc


def criteria_results(summary: dict[str, object], criteria: dict[str, float]) -> dict[str, bool]:
    return {
        "success_rate": float(summary["success_rate"]) >= criteria["min_success_rate"],
        "fall_rate": float(summary["fall_rate"]) <= criteria["max_fall_rate"],
        "mean_steps_executed": float(summary["mean_steps_executed"])
        >= criteria["min_mean_steps_executed"],
        "tracking_success_rate": float(summary["tracking_success_rate"])
        >= criteria["min_tracking_success_rate"],
        "mean_abs_velocity_error": float(summary["mean_abs_velocity_error"])
        <= criteria["max_mean_abs_velocity_error"],
        "mean_abs_yaw_rate_error": float(summary["mean_abs_yaw_rate_error"])
        <= criteria["max_mean_abs_yaw_rate_error"],
    }


def build_walking_baseline_summary(
    *,
    model_path: Path,
    command_sweep: list[tuple[float, float]],
    episodes: int,
    seed: int,
    max_steps: int,
) -> dict[str, object]:
    command_results: list[dict[str, object]] = []
    for index, (command_x, command_yaw) in enumerate(command_sweep):
        summary = evaluate_model_path(
            model_path=model_path,
            episodes=episodes,
            seed=seed + index * episodes,
            command_x=command_x,
            command_yaw=command_yaw,
            sample_command=False,
            max_steps=max_steps,
            deterministic=True,
        )
        checks = criteria_results(summary, DEFAULT_CRITERIA)
        command_results.append(
            {
                "command": [command_x, command_yaw],
                "passed": all(checks.values()),
                "checks": checks,
                "summary": summary,
            }
        )

    return {
        "model_path": str(model_path),
        "episodes_per_command": episodes,
        "max_steps": max_steps,
        "criteria": DEFAULT_CRITERIA,
        "command_sweep": [list(command) for command in command_sweep],
        "overall_pass": all(result["passed"] for result in command_results),
        "command_results": command_results,
        "cross_simulator_playback_ready": False,
        "cross_simulator_playback_note": (
            "MuJoCo walking metrics are now repeatable, but Gazebo playback remains a follow-on "
            "validation step once a walking checkpoint consistently passes the baseline sweep."
        ),
    }


def main() -> None:
    args = parse_args()
    try:
        command_sweep = (
            [parse_command_pair(command) for command in args.command]
            if args.command
            else DEFAULT_COMMAND_SWEEP
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    summary = build_walking_baseline_summary(
        model_path=args.model_path,
        command_sweep=command_sweep,
        episodes=args.episodes,
        seed=args.seed,
        max_steps=args.max_steps,
    )

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
