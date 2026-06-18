import argparse
import json
from pathlib import Path
import warnings

import numpy as np

from humanoid_rl.evaluate_reference_gait import count_support_alternations
from humanoid_rl.env import LOCOMOTION_COMMAND_THRESHOLD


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
        "--clean-reset",
        action="store_true",
        help="Disable reset noise and push velocities during evaluation.",
    )
    parser.add_argument(
        "--reset-noise-scale",
        type=float,
        default=None,
        help="Override joint pose/velocity reset noise scale.",
    )
    parser.add_argument(
        "--base-xy-noise-scale",
        type=float,
        default=None,
        help="Override base x/y reset noise scale.",
    )
    parser.add_argument(
        "--base-tilt-noise-scale",
        type=float,
        default=None,
        help="Override base roll/pitch reset noise scale.",
    )
    parser.add_argument(
        "--push-velocity-scale",
        type=float,
        default=None,
        help="Override initial push velocity scale.",
    )
    parser.add_argument("--disturbance-force-scale", type=float, default=0.0)
    parser.add_argument("--disturbance-start-step", type=int, default=None)
    parser.add_argument("--disturbance-interval-steps", type=int, default=0)
    parser.add_argument("--disturbance-duration-steps", type=int, default=1)
    parser.add_argument(
        "--action-mode",
        choices=("joint", "structured", "recovery"),
        default="joint",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.25,
        help="Scale applied to policy actions before converting them to joint targets.",
    )
    parser.add_argument("--sagittal-action-ratio", type=float, default=1.0)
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
    clean_reset: bool = False,
    action_scale: float = 0.25,
) -> dict[str, object]:
    if not episodes:
        raise ValueError("episodes must not be empty")

    total_rewards = [float(episode["total_reward"]) for episode in episodes]
    steps = [int(episode["steps_executed"]) for episode in episodes]
    final_heights = [float(episode["final_torso_height"]) for episode in episodes]
    final_upright = [float(episode["final_upright_cosine"]) for episode in episodes]
    falls = [bool(episode["terminated"]) for episode in episodes]
    successes = [bool(episode["truncated"]) and not bool(episode["terminated"]) for episode in episodes]
    forward_distances = [float(episode.get("forward_distance", 0.0)) for episode in episodes]
    lateral_displacements = [float(episode.get("lateral_displacement", 0.0)) for episode in episodes]
    mean_forward_velocities = [float(episode.get("mean_forward_velocity", 0.0)) for episode in episodes]
    second_half_forward_velocities = [
        float(episode.get("second_half_forward_velocity", 0.0)) for episode in episodes
    ]
    mean_velocity_tracking_errors = [
        abs(
            float(episode.get("mean_forward_velocity", 0.0))
            - float(episode.get("command", [0.0, 0.0])[0])
        )
        for episode in episodes
    ]
    mean_abs_velocity_errors = [
        float(episode.get("mean_abs_velocity_error", 0.0)) for episode in episodes
    ]
    mean_abs_yaw_rate_errors = [
        float(episode.get("mean_abs_yaw_rate_error", 0.0)) for episode in episodes
    ]
    mean_abs_command_x = [abs(float(episode.get("command", [0.0, 0.0])[0])) for episode in episodes]
    mean_abs_command_yaw = [abs(float(episode.get("command", [0.0, 0.0])[1])) for episode in episodes]
    support_alternations = [int(episode.get("support_alternations", 0)) for episode in episodes]
    second_half_support_alternations = [
        int(episode.get("second_half_support_alternations", 0)) for episode in episodes
    ]
    single_support_steps = [int(episode.get("single_support_steps", 0)) for episode in episodes]
    second_half_single_support_steps = [
        int(episode.get("second_half_single_support_steps", 0)) for episode in episodes
    ]
    tracking_successes = []
    locomotion_successes = []
    for episode, velocity_tracking_error in zip(episodes, mean_velocity_tracking_errors):
        command = episode.get("command", [0.0, 0.0])
        velocity_tolerance = max(0.005, 0.5 * abs(float(command[0])))
        yaw_rate_tolerance = max(0.1, 0.5 * abs(float(command[1])))
        tracking_successes.append(
            bool(velocity_tracking_error <= velocity_tolerance)
            and bool(episode.get("mean_abs_yaw_rate_error", 0.0) <= yaw_rate_tolerance)
        )
        locomotion_successes.append(
            abs(float(command[0])) <= LOCOMOTION_COMMAND_THRESHOLD
            or (
                int(episode.get("second_half_support_alternations", 0)) >= 1
                and int(episode.get("second_half_single_support_steps", 0)) >= 10
            )
        )
    task_successes = [
        survival_success and tracking_success and locomotion_success
        for survival_success, tracking_success, locomotion_success in zip(
            successes, tracking_successes, locomotion_successes
        )
    ]
    survivor_indices = [index for index, success in enumerate(successes) if success]

    def survivor_mean(values: list[float] | list[int]) -> float:
        if not survivor_indices:
            return 0.0
        return float(np.mean([values[index] for index in survivor_indices]))

    return {
        "model_path": str(model_path),
        "episodes": len(episodes),
        "deterministic": deterministic,
        "sample_command": sample_command,
        "clean_reset": clean_reset,
        "action_scale": action_scale,
        "max_steps": max_steps,
        "mean_total_reward": float(np.mean(total_rewards)),
        "min_total_reward": float(np.min(total_rewards)),
        "max_total_reward": float(np.max(total_rewards)),
        "mean_steps_executed": float(np.mean(steps)),
        "mean_final_torso_height": float(np.mean(final_heights)),
        "mean_final_upright_cosine": float(np.mean(final_upright)),
        "fall_rate": float(np.mean(falls)),
        "success_rate": float(np.mean(successes)),
        "tracking_success_rate": float(np.mean(tracking_successes)),
        "locomotion_success_rate": float(np.mean(locomotion_successes)),
        "task_success_rate": float(np.mean(task_successes)),
        "mean_forward_distance": float(np.mean(forward_distances)),
        "mean_lateral_displacement": float(np.mean(lateral_displacements)),
        "mean_forward_velocity": float(np.mean(mean_forward_velocities)),
        "mean_surviving_forward_distance": survivor_mean(forward_distances),
        "mean_surviving_forward_velocity": survivor_mean(mean_forward_velocities),
        "mean_second_half_forward_velocity": float(
            np.mean(second_half_forward_velocities)
        ),
        "mean_surviving_second_half_forward_velocity": survivor_mean(
            second_half_forward_velocities
        ),
        "mean_surviving_velocity_tracking_error": survivor_mean(
            mean_velocity_tracking_errors
        ),
        "mean_surviving_support_alternations": survivor_mean(support_alternations),
        "mean_velocity_tracking_error": float(np.mean(mean_velocity_tracking_errors)),
        "mean_abs_velocity_error": float(np.mean(mean_abs_velocity_errors)),
        "mean_abs_yaw_rate_error": float(np.mean(mean_abs_yaw_rate_errors)),
        "mean_abs_command_x": float(np.mean(mean_abs_command_x)),
        "mean_abs_command_yaw": float(np.mean(mean_abs_command_yaw)),
        "mean_support_alternations": float(np.mean(support_alternations)),
        "mean_second_half_support_alternations": float(
            np.mean(second_half_support_alternations)
        ),
        "mean_single_support_steps": float(np.mean(single_support_steps)),
        "mean_second_half_single_support_steps": float(
            np.mean(second_half_single_support_steps)
        ),
        "episodes_data": episodes,
    }


def _make_reset_options(args: argparse.Namespace) -> dict[str, object]:
    reset_options: dict[str, object] = {"sample_command": args.sample_command}
    if not args.sample_command:
        reset_options["command"] = np.array([args.command_x, args.command_yaw], dtype=np.float64)
    return reset_options


def evaluate_model_path(
    *,
    model_path: Path,
    episodes: int,
    seed: int,
    command_x: float,
    command_yaw: float,
    sample_command: bool,
    clean_reset: bool,
    action_mode: str,
    action_scale: float,
    max_steps: int,
    deterministic: bool,
    sagittal_action_ratio: float = 1.0,
    reset_noise_scale: float | None = None,
    base_xy_noise_scale: float | None = None,
    base_tilt_noise_scale: float | None = None,
    push_velocity_scale: float | None = None,
    disturbance_force_scale: float = 0.0,
    disturbance_start_step: int | None = None,
    disturbance_interval_steps: int = 0,
    disturbance_duration_steps: int = 1,
) -> dict[str, object]:
    from humanoid_rl.env import HumanoidStandEnv

    warnings.filterwarnings(
        "ignore",
        message="Unable to import Axes3D.*",
        category=UserWarning,
    )
    from stable_baselines3 import PPO

    if not model_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    class _Args:
        pass

    reset_args = _Args()
    reset_args.sample_command = sample_command
    reset_args.command_x = command_x
    reset_args.command_yaw = command_yaw

    model = PPO.load(str(model_path))
    episodes_data: list[dict[str, object]] = []
    reset_options = _make_reset_options(reset_args)

    for episode_index in range(episodes):
        env_kwargs = {
            "max_episode_steps": max_steps,
            "action_mode": action_mode,
            "action_scale": action_scale,
            "sagittal_action_ratio": sagittal_action_ratio,
            "disturbance_force_scale": disturbance_force_scale,
            "disturbance_start_step": disturbance_start_step,
            "disturbance_interval_steps": disturbance_interval_steps,
            "disturbance_duration_steps": disturbance_duration_steps,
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
        if reset_noise_scale is not None:
            env_kwargs["reset_noise_scale"] = reset_noise_scale
        if base_xy_noise_scale is not None:
            env_kwargs["base_xy_noise_scale"] = base_xy_noise_scale
        if base_tilt_noise_scale is not None:
            env_kwargs["base_tilt_noise_scale"] = base_tilt_noise_scale
        if push_velocity_scale is not None:
            env_kwargs["push_velocity_scale"] = push_velocity_scale
        env = HumanoidStandEnv(**env_kwargs)
        observation, info = env.reset(seed=seed + episode_index, options=reset_options)

        total_reward = 0.0
        terminated = False
        truncated = False
        contact_history: list[tuple[float, float]] = []
        velocity_history: list[float] = []

        while not terminated and not truncated:
            action, _ = model.predict(observation, deterministic=deterministic)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            contact_history.append(tuple(info["foot_contacts"]))
            velocity_history.append(float(env.data.qvel[0]))

        second_half_contacts = contact_history[len(contact_history) // 2 :]
        second_half_velocities = velocity_history[len(velocity_history) // 2 :]

        episodes_data.append(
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
                "second_half_forward_velocity": float(np.mean(second_half_velocities)),
                "mean_abs_velocity_error": info["mean_abs_velocity_error"],
                "mean_abs_yaw_rate_error": info["mean_abs_yaw_rate_error"],
                "disturbance_count": info["disturbance_count"],
                "support_alternations": count_support_alternations(contact_history),
                "second_half_support_alternations": count_support_alternations(
                    second_half_contacts
                ),
                "single_support_steps": sum(
                    contact in ((1.0, 0.0), (0.0, 1.0)) for contact in contact_history
                ),
                "second_half_single_support_steps": sum(
                    contact in ((1.0, 0.0), (0.0, 1.0))
                    for contact in second_half_contacts
                ),
            }
        )
        env.close()

    summary = summarize_episodes(
        episodes_data,
        model_path=model_path,
        deterministic=deterministic,
        sample_command=sample_command,
        clean_reset=clean_reset,
        action_scale=action_scale,
        max_steps=max_steps,
    )
    summary["reset_scales"] = {
        "reset_noise_scale": reset_noise_scale,
        "base_xy_noise_scale": base_xy_noise_scale,
        "base_tilt_noise_scale": base_tilt_noise_scale,
        "push_velocity_scale": push_velocity_scale,
    }
    summary["sagittal_action_ratio"] = sagittal_action_ratio
    summary["action_mode"] = action_mode
    summary["disturbance"] = {
        "force_scale": disturbance_force_scale,
        "start_step": disturbance_start_step,
        "interval_steps": disturbance_interval_steps,
        "duration_steps": disturbance_duration_steps,
    }
    return summary


def main() -> None:
    try:
        import stable_baselines3  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 and torch are required. Install them in .venv before running policy evaluation."
        ) from exc

    args = parse_args()
    try:
        summary = evaluate_model_path(
            model_path=args.model_path,
            episodes=args.episodes,
            seed=args.seed,
            command_x=args.command_x,
            command_yaw=args.command_yaw,
            sample_command=args.sample_command,
            clean_reset=args.clean_reset,
            action_mode=args.action_mode,
            action_scale=args.action_scale,
            sagittal_action_ratio=args.sagittal_action_ratio,
            reset_noise_scale=args.reset_noise_scale,
            base_xy_noise_scale=args.base_xy_noise_scale,
            base_tilt_noise_scale=args.base_tilt_noise_scale,
            push_velocity_scale=args.push_velocity_scale,
            disturbance_force_scale=args.disturbance_force_scale,
            disturbance_start_step=args.disturbance_start_step,
            disturbance_interval_steps=args.disturbance_interval_steps,
            disturbance_duration_steps=args.disturbance_duration_steps,
            max_steps=args.max_steps,
            deterministic=not args.stochastic,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    if args.episodes_json is not None:
        args.episodes_json.parent.mkdir(parents=True, exist_ok=True)
        args.episodes_json.write_text(
            json.dumps(summary["episodes_data"], indent=2, sort_keys=True)
        )

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
