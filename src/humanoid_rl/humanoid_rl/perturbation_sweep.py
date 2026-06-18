import argparse
import json
from pathlib import Path

from humanoid_rl.evaluate_policy import evaluate_model_path


DEFAULT_MULTIPLIERS = "0,0.25,0.5,0.75,1.0,1.25,1.5,2.0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a checkpoint across increasing perturbation levels."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        required=True,
        help="Path to a Stable-Baselines3 PPO checkpoint .zip file.",
    )
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per level.")
    parser.add_argument("--seed", type=int, default=0, help="Base seed for each level.")
    parser.add_argument(
        "--multipliers",
        default=DEFAULT_MULTIPLIERS,
        help="Comma-separated multipliers applied to the base perturbation scales.",
    )
    parser.add_argument("--reset-noise-scale", type=float, default=0.02)
    parser.add_argument("--base-xy-noise-scale", type=float, default=0.01)
    parser.add_argument("--base-tilt-noise-scale", type=float, default=0.08)
    parser.add_argument("--push-velocity-scale", type=float, default=0.08)
    parser.add_argument("--disturbance-force-scale", type=float, default=0.0)
    parser.add_argument("--disturbance-interval-steps", type=int, default=0)
    parser.add_argument("--disturbance-duration-steps", type=int, default=1)
    parser.add_argument(
        "--action-mode",
        choices=("joint", "structured", "recovery"),
        default="joint",
    )
    parser.add_argument("--action-scale", type=float, default=0.25)
    parser.add_argument("--max-steps", type=int, default=1_000)
    parser.add_argument("--min-success-rate", type=float, default=0.8)
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON path for the sweep summary.",
    )
    return parser.parse_args()


def parse_multipliers(value: str) -> list[float]:
    try:
        multipliers = [float(piece.strip()) for piece in value.split(",") if piece.strip()]
    except ValueError as exc:
        raise SystemExit(f"Invalid --multipliers value: {value!r}") from exc
    if not multipliers:
        raise SystemExit("--multipliers must contain at least one number")
    if any(multiplier < 0.0 for multiplier in multipliers):
        raise SystemExit("--multipliers must be non-negative")
    return multipliers


def main() -> None:
    args = parse_args()
    multipliers = parse_multipliers(args.multipliers)

    results: list[dict[str, object]] = []
    for multiplier in multipliers:
        scales = {
            "reset_noise_scale": args.reset_noise_scale * multiplier,
            "base_xy_noise_scale": args.base_xy_noise_scale * multiplier,
            "base_tilt_noise_scale": args.base_tilt_noise_scale * multiplier,
            "push_velocity_scale": args.push_velocity_scale * multiplier,
            "disturbance_force_scale": args.disturbance_force_scale * multiplier,
        }
        summary = evaluate_model_path(
            model_path=args.model_path,
            episodes=args.episodes,
            seed=args.seed,
            command_x=0.0,
            command_yaw=0.0,
            sample_command=False,
            clean_reset=False,
            action_mode=args.action_mode,
            action_scale=args.action_scale,
            max_steps=args.max_steps,
            deterministic=True,
            disturbance_interval_steps=args.disturbance_interval_steps,
            disturbance_duration_steps=args.disturbance_duration_steps,
            **scales,
        )
        passed = float(summary["success_rate"]) >= args.min_success_rate
        results.append(
            {
                "multiplier": multiplier,
                "passed": passed,
                "scales": scales,
                "summary": {
                    key: value
                    for key, value in summary.items()
                    if key != "episodes_data"
                },
            }
        )

    passed_multipliers = [
        float(result["multiplier"]) for result in results if bool(result["passed"])
    ]
    payload = {
        "model_path": str(args.model_path),
        "episodes_per_level": args.episodes,
        "max_steps": args.max_steps,
        "min_success_rate": args.min_success_rate,
        "base_scales": {
            "reset_noise_scale": args.reset_noise_scale,
            "base_xy_noise_scale": args.base_xy_noise_scale,
            "base_tilt_noise_scale": args.base_tilt_noise_scale,
            "push_velocity_scale": args.push_velocity_scale,
            "disturbance_force_scale": args.disturbance_force_scale,
        },
        "disturbance_interval_steps": args.disturbance_interval_steps,
        "disturbance_duration_steps": args.disturbance_duration_steps,
        "max_passing_multiplier": max(passed_multipliers) if passed_multipliers else None,
        "results": results,
    }

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True))

    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
