import argparse
import json
from pathlib import Path

import numpy as np

from humanoid_rl.evaluate_policy import summarize_episodes
from humanoid_rl.evaluate_reference_gait import count_support_alternations
from humanoid_rl.env import HumanoidStandEnv


DEFAULT_RESET_RANDOMIZATION = {
    "joint_position": 0.02,
    "base_position": 0.01,
    "base_tilt": 0.08,
    "push_velocity": 0.08,
}


def curriculum_progress(training_progress: float, ramp_fraction: float) -> float:
    return float(np.clip(training_progress / ramp_fraction, 0.0, 1.0))


def curriculum_value(
    start: float, target: float, training_progress: float, ramp_fraction: float
) -> float:
    progress = curriculum_progress(training_progress, ramp_fraction)
    return start + progress * (target - start)


def checkpoint_score(
    summary: dict[str, object],
    *,
    min_survival_rate: float = 0.5,
    min_locomotion_rate: float = 0.8,
) -> float:
    """Rank task performance only after survival and locomotion guardrails pass."""
    survival_rate = float(summary["success_rate"])
    locomotion_rate = float(summary["locomotion_success_rate"])
    feasible = (
        survival_rate >= min_survival_rate
        and locomotion_rate >= min_locomotion_rate
    )
    gate_score = 100_000.0 * survival_rate + 10_000.0 * locomotion_rate
    if not feasible:
        return gate_score
    sustained_velocity = float(
        summary.get(
            "mean_surviving_second_half_forward_velocity",
            summary.get(
                "mean_surviving_forward_velocity",
                summary["mean_forward_velocity"],
            ),
        )
    )
    return float(
        2_000_000.0
        + 1_000_000.0 * float(summary["task_success_rate"])
        + 100_000.0 * survival_rate
        + 50_000.0 * locomotion_rate
        + 10_000.0 * float(summary["tracking_success_rate"])
        + 1_000_000.0 * sustained_velocity
        - 1_000.0
        * float(
            summary.get(
                "mean_surviving_velocity_tracking_error",
                summary["mean_velocity_tracking_error"],
            )
        )
        - 100.0 * float(summary["mean_lateral_displacement"])
    )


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
        "--eval-seed",
        type=int,
        default=10_000,
        help="Base seed for held-out checkpoint and final evaluation episodes.",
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
        "--command-curriculum-start",
        type=float,
        default=None,
        help="Ramp forward command from this value to --command-x during training.",
    )
    parser.add_argument(
        "--command-curriculum-fraction",
        type=float,
        default=0.5,
        help="Fraction of training used to reach --command-x.",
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
        "--reset-curriculum",
        action="store_true",
        help="Ramp reset randomization from zero to the environment defaults during training.",
    )
    parser.add_argument(
        "--reset-curriculum-fraction",
        type=float,
        default=0.5,
        help="Fraction of training used to reach full reset randomization.",
    )
    parser.add_argument(
        "--action-mode",
        choices=("joint", "structured", "recovery"),
        default="joint",
        help="Use joint, six-coordinate structured, or eight-coordinate recovery residuals.",
    )
    parser.add_argument(
        "--action-scale",
        type=float,
        default=0.25,
        help="Scale applied to policy actions before converting them to joint targets.",
    )
    parser.add_argument(
        "--action-scale-curriculum-start",
        type=float,
        default=None,
        help="Ramp residual authority from this scale to --action-scale.",
    )
    parser.add_argument(
        "--action-scale-curriculum-fraction",
        type=float,
        default=0.5,
        help="Fraction of training used to reach full residual authority.",
    )
    parser.add_argument(
        "--sagittal-action-ratio",
        type=float,
        default=1.0,
        help="Fraction of residual authority retained on hip/knee/ankle pitch joints.",
    )
    parser.add_argument(
        "--sagittal-action-curriculum-start",
        type=float,
        default=None,
        help="Ramp sagittal residual authority from this ratio to --sagittal-action-ratio.",
    )
    parser.add_argument(
        "--sagittal-action-curriculum-fraction",
        type=float,
        default=0.5,
        help="Fraction of training used to reach full configured sagittal authority.",
    )
    parser.add_argument(
        "--reward-scale",
        type=float,
        default=0.1,
        help="Scale rewards returned to PPO while retaining unscaled reward terms in info.",
    )
    parser.add_argument(
        "--recovery-progress-weight",
        type=float,
        default=0.0,
        help="Reward signed per-second reduction in lateral and tilt recovery error.",
    )
    parser.add_argument("--disturbance-force-scale", type=float, default=0.0)
    parser.add_argument(
        "--disturbance-start-step",
        type=int,
        default=None,
        help="First 1-indexed disturbance step; with interval 0 this creates one pulse.",
    )
    parser.add_argument(
        "--disturbance-curriculum-start",
        type=float,
        default=None,
        help="Linearly increase force scale from this value to --disturbance-force-scale.",
    )
    parser.add_argument("--disturbance-interval-steps", type=int, default=0)
    parser.add_argument("--disturbance-duration-steps", type=int, default=1)
    parser.add_argument(
        "--training-episode-steps",
        type=int,
        default=1_000,
        help="Training horizon; shorten it to oversample post-disturbance recovery.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Continue training an existing PPO checkpoint instead of initializing a new policy.",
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
        "--ppo-rollout-steps",
        type=int,
        default=256,
        help="Environment steps collected before each PPO update.",
    )
    parser.add_argument(
        "--log-std-init",
        type=float,
        default=-2.0,
        help="Initial log standard deviation for PPO's Gaussian action distribution.",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="PPO learning rate. Use a smaller value for checkpoint continuation.",
    )
    parser.add_argument("--gamma", type=float, default=0.99, help="PPO reward discount factor.")
    parser.add_argument("--gae-lambda", type=float, default=0.95, help="GAE lambda.")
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
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=0,
        help="Evaluate and preserve the best checkpoint every N training steps; 0 disables it.",
    )
    parser.add_argument(
        "--eval-patience",
        type=int,
        default=3,
        help="Stop after this many periodic evaluations without a score improvement; 0 disables stopping.",
    )
    parser.add_argument(
        "--checkpoint-eval-episodes",
        type=int,
        default=3,
        help="Seeded episodes used for each periodic checkpoint evaluation.",
    )
    parser.add_argument("--min-survival-rate", type=float, default=0.5)
    parser.add_argument("--min-locomotion-rate", type=float, default=0.8)
    parser.add_argument(
        "--best-model-out",
        type=Path,
        default=None,
        help="Path prefix for the best periodic checkpoint; defaults to MODEL_OUT_best.",
    )
    parser.add_argument(
        "--eval-history-json",
        type=Path,
        default=None,
        help="Optional path for periodic checkpoint scores and metrics.",
    )
    return parser.parse_args()


def _make_env(
    *,
    command_x: float,
    command_yaw: float,
    sample_command: bool,
    clean_reset: bool,
    action_mode: str,
    action_scale: float,
    sagittal_action_ratio: float,
    reward_scale: float,
    recovery_progress_weight: float,
    max_episode_steps: int,
    disturbance_force_scale: float,
    disturbance_start_step: int | None,
    disturbance_interval_steps: int,
    disturbance_duration_steps: int,
) -> HumanoidStandEnv:
    env_kwargs = {
        "action_mode": action_mode,
        "action_scale": action_scale,
        "sagittal_action_ratio": sagittal_action_ratio,
        "reward_scale": reward_scale,
        "recovery_progress_weight": recovery_progress_weight,
        "max_episode_steps": max_episode_steps,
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
    action_mode: str,
    action_scale: float,
    sagittal_action_ratio: float,
    reward_scale: float,
    recovery_progress_weight: float,
    max_steps: int,
    episodes: int,
    seed: int,
    model_path: Path,
    disturbance_force_scale: float,
    disturbance_start_step: int | None,
    disturbance_interval_steps: int,
    disturbance_duration_steps: int,
) -> dict[str, object]:
    episode_metrics: list[dict[str, object]] = []
    for episode_index in range(episodes):
        env_kwargs = {
            "max_episode_steps": max_steps,
            "action_mode": action_mode,
            "action_scale": action_scale,
            "sagittal_action_ratio": sagittal_action_ratio,
            "reward_scale": reward_scale,
            "recovery_progress_weight": recovery_progress_weight,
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
        env = HumanoidStandEnv(**env_kwargs)
        reset_options: dict[str, object] = {"sample_command": sample_command}
        if not sample_command:
            reset_options["command"] = np.array([command_x, command_yaw], dtype=np.float64)

        observation, info = env.reset(seed=seed + episode_index, options=reset_options)
        total_reward = 0.0
        terminated = False
        truncated = False
        contact_history: list[tuple[float, float]] = []
        velocity_history: list[float] = []
        while not terminated and not truncated:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            contact_history.append(tuple(info["foot_contacts"]))
            velocity_history.append(float(env.data.qvel[0]))

        second_half_contacts = contact_history[len(contact_history) // 2 :]
        second_half_velocities = velocity_history[len(velocity_history) // 2 :]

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
        from stable_baselines3.common.callbacks import BaseCallback
        from stable_baselines3.common.monitor import Monitor
    except ImportError as exc:
        raise SystemExit(
            "stable-baselines3 and torch are required. Install them in .venv before running PPO training."
        ) from exc

    args = parse_args()
    if args.reward_scale <= 0.0:
        raise SystemExit("--reward-scale must be positive")
    if args.recovery_progress_weight < 0.0:
        raise SystemExit("--recovery-progress-weight must be non-negative")
    if not 0.0 <= args.action_scale <= 1.0:
        raise SystemExit("--action-scale must be in [0, 1]")
    if not 0.0 < args.action_scale_curriculum_fraction <= 1.0:
        raise SystemExit("--action-scale-curriculum-fraction must be in (0, 1]")
    if args.action_scale_curriculum_start is not None:
        if not 0.0 <= args.action_scale_curriculum_start <= args.action_scale:
            raise SystemExit(
                "--action-scale-curriculum-start must be in [0, target scale]"
            )
    if not 0.0 <= args.sagittal_action_ratio <= 1.0:
        raise SystemExit("--sagittal-action-ratio must be in [0, 1]")
    if not 0.0 < args.sagittal_action_curriculum_fraction <= 1.0:
        raise SystemExit("--sagittal-action-curriculum-fraction must be in (0, 1]")
    if args.sagittal_action_curriculum_start is not None:
        if not 0.0 <= args.sagittal_action_curriculum_start <= args.sagittal_action_ratio:
            raise SystemExit(
                "--sagittal-action-curriculum-start must be in [0, target ratio]"
            )
    if args.clean_reset and args.reset_curriculum:
        raise SystemExit("--clean-reset and --reset-curriculum are mutually exclusive")
    if not 0.0 < args.reset_curriculum_fraction <= 1.0:
        raise SystemExit("--reset-curriculum-fraction must be in (0, 1]")
    if not 0.0 < args.command_curriculum_fraction <= 1.0:
        raise SystemExit("--command-curriculum-fraction must be in (0, 1]")
    if args.command_curriculum_start is not None:
        if args.sample_command:
            raise SystemExit("--command-curriculum-start cannot be used with --sample-command")
        if args.command_x * args.command_curriculum_start < 0.0:
            raise SystemExit(
                "command curriculum start and target must have the same direction"
            )
        if abs(args.command_curriculum_start) > abs(args.command_x):
            raise SystemExit("command curriculum start must not exceed the target magnitude")
    if not 0.0 <= args.min_survival_rate <= 1.0:
        raise SystemExit("--min-survival-rate must be in [0, 1]")
    if not 0.0 <= args.min_locomotion_rate <= 1.0:
        raise SystemExit("--min-locomotion-rate must be in [0, 1]")
    if args.eval_interval < 0 or args.eval_patience < 0:
        raise SystemExit("--eval-interval and --eval-patience must be non-negative")
    if args.checkpoint_eval_episodes <= 0:
        raise SystemExit("--checkpoint-eval-episodes must be positive")
    if args.training_episode_steps < 2:
        raise SystemExit("--training-episode-steps must be at least 2")
    if args.disturbance_start_step is not None:
        if args.disturbance_start_step < 1:
            raise SystemExit("--disturbance-start-step must be at least 1")
        if args.disturbance_start_step >= args.training_episode_steps:
            raise SystemExit(
                "--disturbance-start-step must precede --training-episode-steps"
            )
    if args.ppo_rollout_steps < 64:
        raise SystemExit("--ppo-rollout-steps must be at least 64")
    if args.disturbance_curriculum_start is not None:
        if args.disturbance_curriculum_start < 0.0:
            raise SystemExit("--disturbance-curriculum-start must be non-negative")
        if args.disturbance_curriculum_start > args.disturbance_force_scale:
            raise SystemExit(
                "--disturbance-curriculum-start must not exceed --disturbance-force-scale"
            )
    args.model_out.parent.mkdir(parents=True, exist_ok=True)

    class LinearDisturbanceCurriculum(BaseCallback):
        def __init__(self, start: float, target: float) -> None:
            super().__init__()
            self.start = start
            self.target = target

        def _on_step(self) -> bool:
            progress = 1.0 - self.model._current_progress_remaining
            force_scale = self.start + progress * (self.target - self.start)
            self.training_env.env_method("set_disturbance_force_scale", force_scale)
            return True

    class LinearResetCurriculum(BaseCallback):
        def _on_step(self) -> bool:
            progress = 1.0 - self.model._current_progress_remaining
            reset_progress = curriculum_progress(progress, args.reset_curriculum_fraction)
            self.training_env.env_method(
                "set_reset_randomization",
                **{
                    name: reset_progress * target
                    for name, target in DEFAULT_RESET_RANDOMIZATION.items()
                },
            )
            return True

    class LinearCommandCurriculum(BaseCallback):
        def _on_step(self) -> bool:
            progress = 1.0 - self.model._current_progress_remaining
            command_x = curriculum_value(
                args.command_curriculum_start,
                args.command_x,
                progress,
                args.command_curriculum_fraction,
            )
            self.training_env.env_method(
                "set_fixed_command",
                linear_x=command_x,
                yaw_rate=args.command_yaw,
            )
            return True

    class LinearSagittalAuthorityCurriculum(BaseCallback):
        def _on_step(self) -> bool:
            progress = 1.0 - self.model._current_progress_remaining
            ratio = curriculum_value(
                args.sagittal_action_curriculum_start,
                args.sagittal_action_ratio,
                progress,
                args.sagittal_action_curriculum_fraction,
            )
            self.training_env.env_method("set_sagittal_action_ratio", ratio)
            return True

    class LinearActionScaleCurriculum(BaseCallback):
        def _on_step(self) -> bool:
            progress = 1.0 - self.model._current_progress_remaining
            scale = curriculum_value(
                args.action_scale_curriculum_start,
                args.action_scale,
                progress,
                args.action_scale_curriculum_fraction,
            )
            self.training_env.env_method("set_action_scale", scale)
            return True

    class WalkingCheckpointCallback(BaseCallback):
        def __init__(self) -> None:
            super().__init__()
            self.best_score = -np.inf
            self.evaluations_without_improvement = 0
            self.history: list[dict[str, object]] = []
            self.next_evaluation_step = 0
            self.stopped_early = False
            self.best_model_out = args.best_model_out or args.model_out.with_name(
                f"{args.model_out.name}_best"
            )

        def _evaluate_and_maybe_save(self) -> bool:
            summary = _evaluate_model(
                self.model,
                command_x=args.command_x,
                command_yaw=args.command_yaw,
                sample_command=args.sample_command,
                clean_reset=args.clean_reset,
                action_mode=args.action_mode,
                action_scale=args.action_scale,
                sagittal_action_ratio=args.sagittal_action_ratio,
                reward_scale=args.reward_scale,
                recovery_progress_weight=args.recovery_progress_weight,
                max_steps=1_000,
                episodes=args.checkpoint_eval_episodes,
                seed=args.eval_seed,
                model_path=self.best_model_out,
                disturbance_force_scale=args.disturbance_force_scale,
                disturbance_start_step=args.disturbance_start_step,
                disturbance_interval_steps=args.disturbance_interval_steps,
                disturbance_duration_steps=args.disturbance_duration_steps,
            )
            score = checkpoint_score(
                summary,
                min_survival_rate=args.min_survival_rate,
                min_locomotion_rate=args.min_locomotion_rate,
            )
            record = {
                "timesteps": int(self.model.num_timesteps),
                "score": score,
                "improved": bool(score > self.best_score),
                "summary": summary,
            }
            self.history.append(record)
            if score > self.best_score:
                self.best_score = score
                self.evaluations_without_improvement = 0
                self.best_model_out.parent.mkdir(parents=True, exist_ok=True)
                self.model.save(str(self.best_model_out))
            else:
                training_progress = 1.0 - self.model._current_progress_remaining
                reset_curriculum_complete = (
                    not args.reset_curriculum
                    or training_progress >= args.reset_curriculum_fraction
                )
                command_curriculum_complete = (
                    args.command_curriculum_start is None
                    or training_progress >= args.command_curriculum_fraction
                )
                authority_curriculum_complete = (
                    args.sagittal_action_curriculum_start is None
                    or training_progress >= args.sagittal_action_curriculum_fraction
                )
                action_scale_curriculum_complete = (
                    args.action_scale_curriculum_start is None
                    or training_progress >= args.action_scale_curriculum_fraction
                )
                if (
                    reset_curriculum_complete
                    and command_curriculum_complete
                    and authority_curriculum_complete
                    and action_scale_curriculum_complete
                ):
                    self.evaluations_without_improvement += 1
                else:
                    self.evaluations_without_improvement = 0
            if args.eval_history_json is not None:
                args.eval_history_json.parent.mkdir(parents=True, exist_ok=True)
                args.eval_history_json.write_text(
                    json.dumps(self.history, indent=2, sort_keys=True)
                )
            if (
                args.eval_patience > 0
                and self.evaluations_without_improvement >= args.eval_patience
            ):
                self.stopped_early = True
                return False
            return True

        def _on_training_start(self) -> None:
            self._evaluate_and_maybe_save()
            self.next_evaluation_step = self.model.num_timesteps + args.eval_interval

        def _on_step(self) -> bool:
            if self.model.num_timesteps < self.next_evaluation_step:
                return True
            self.next_evaluation_step += args.eval_interval
            return self._evaluate_and_maybe_save()

    training_force_scale = (
        args.disturbance_curriculum_start
        if args.disturbance_curriculum_start is not None
        else args.disturbance_force_scale
    )

    train_env = Monitor(
        _make_env(
            command_x=(
                args.command_curriculum_start
                if args.command_curriculum_start is not None
                else args.command_x
            ),
            command_yaw=args.command_yaw,
            sample_command=args.sample_command,
            clean_reset=args.clean_reset or args.reset_curriculum,
            action_mode=args.action_mode,
            action_scale=(
                args.action_scale_curriculum_start
                if args.action_scale_curriculum_start is not None
                else args.action_scale
            ),
            sagittal_action_ratio=(
                args.sagittal_action_curriculum_start
                if args.sagittal_action_curriculum_start is not None
                else args.sagittal_action_ratio
            ),
            reward_scale=args.reward_scale,
            recovery_progress_weight=args.recovery_progress_weight,
            max_episode_steps=args.training_episode_steps,
            disturbance_force_scale=training_force_scale,
            disturbance_start_step=args.disturbance_start_step,
            disturbance_interval_steps=args.disturbance_interval_steps,
            disturbance_duration_steps=args.disturbance_duration_steps,
        )
    )

    policy_kwargs = {
        "net_arch": {
            "pi": [args.policy_hidden_size, args.policy_hidden_size],
            "vf": [args.policy_hidden_size, args.policy_hidden_size],
        },
        "log_std_init": args.log_std_init,
    }
    if args.resume_from is not None:
        if not args.resume_from.exists():
            raise SystemExit(f"Checkpoint not found: {args.resume_from}")
        model = PPO.load(
            str(args.resume_from),
            env=train_env,
            custom_objects={
                "learning_rate": args.learning_rate,
                "gamma": args.gamma,
                "gae_lambda": args.gae_lambda,
            },
        )
    else:
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            verbose=1,
            seed=args.seed,
            n_steps=args.ppo_rollout_steps,
            batch_size=64,
            learning_rate=args.learning_rate,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            policy_kwargs=policy_kwargs,
        )
    callbacks = []
    if args.reset_curriculum:
        callbacks.append(LinearResetCurriculum())
    if args.command_curriculum_start is not None:
        callbacks.append(LinearCommandCurriculum())
    if args.sagittal_action_curriculum_start is not None:
        callbacks.append(LinearSagittalAuthorityCurriculum())
    if args.action_scale_curriculum_start is not None:
        callbacks.append(LinearActionScaleCurriculum())
    if args.disturbance_curriculum_start is not None:
        callbacks.append(
            LinearDisturbanceCurriculum(
                args.disturbance_curriculum_start,
                args.disturbance_force_scale,
            )
        )
    checkpoint_callback = None
    if args.eval_interval > 0:
        checkpoint_callback = WalkingCheckpointCallback()
        callbacks.append(checkpoint_callback)

    training_start_timesteps = int(model.num_timesteps)
    model.learn(
        total_timesteps=args.total_timesteps,
        progress_bar=False,
        reset_num_timesteps=args.resume_from is None,
        callback=callbacks or None,
    )
    model.save(str(args.model_out))
    train_env.close()

    rollout_env = _make_env(
        command_x=args.command_x,
        command_yaw=args.command_yaw,
        sample_command=args.sample_command,
        clean_reset=args.clean_reset,
        action_mode=args.action_mode,
        action_scale=args.action_scale,
        sagittal_action_ratio=args.sagittal_action_ratio,
        reward_scale=args.reward_scale,
        recovery_progress_weight=args.recovery_progress_weight,
        max_episode_steps=args.rollout_steps,
        disturbance_force_scale=args.disturbance_force_scale,
        disturbance_start_step=args.disturbance_start_step,
        disturbance_interval_steps=args.disturbance_interval_steps,
        disturbance_duration_steps=args.disturbance_duration_steps,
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
        action_mode=args.action_mode,
        action_scale=args.action_scale,
        sagittal_action_ratio=args.sagittal_action_ratio,
        reward_scale=args.reward_scale,
        recovery_progress_weight=args.recovery_progress_weight,
        max_steps=1_000,
        episodes=args.eval_episodes,
        seed=args.eval_seed,
        model_path=args.model_out,
        disturbance_force_scale=args.disturbance_force_scale,
        disturbance_start_step=args.disturbance_start_step,
        disturbance_interval_steps=args.disturbance_interval_steps,
        disturbance_duration_steps=args.disturbance_duration_steps,
    )
    if args.eval_summary_json is not None:
        args.eval_summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.eval_summary_json.write_text(json.dumps(evaluation_summary, indent=2, sort_keys=True))

    summary = {
        "model_path": str(args.model_out),
        "training_seed": args.seed,
        "evaluation_seed": args.eval_seed,
        "total_timesteps": args.total_timesteps,
        "requested_training_timesteps": args.total_timesteps,
        "completed_training_timesteps": int(model.num_timesteps) - training_start_timesteps,
        "model_timesteps": int(model.num_timesteps),
        "steps_executed": steps_executed,
        "terminated": info["terminated"],
        "truncated": info["truncated"],
        "command": info["command"],
        "foot_contacts": info["foot_contacts"],
        "total_reward": total_reward,
        "reward_terms": info["reward_terms"],
        "eval_episodes": args.eval_episodes,
        "clean_reset": args.clean_reset,
        "reset_curriculum": args.reset_curriculum,
        "reset_curriculum_fraction": args.reset_curriculum_fraction,
        "command_curriculum": {
            "start": args.command_curriculum_start,
            "target": args.command_x,
            "fraction": args.command_curriculum_fraction,
        },
        "action_scale": args.action_scale,
        "action_scale_curriculum": {
            "start": args.action_scale_curriculum_start,
            "target": args.action_scale,
            "fraction": args.action_scale_curriculum_fraction,
        },
        "action_mode": args.action_mode,
        "sagittal_action_ratio": args.sagittal_action_ratio,
        "sagittal_action_curriculum": {
            "start": args.sagittal_action_curriculum_start,
            "target": args.sagittal_action_ratio,
            "fraction": args.sagittal_action_curriculum_fraction,
        },
        "reward_scale": args.reward_scale,
        "recovery_progress_weight": args.recovery_progress_weight,
        "training_episode_steps": args.training_episode_steps,
        "log_std_init": args.log_std_init,
        "learning_rate": args.learning_rate,
        "gamma": args.gamma,
        "gae_lambda": args.gae_lambda,
        "ppo_rollout_steps": args.ppo_rollout_steps,
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "periodic_evaluation": {
            "interval": args.eval_interval,
            "patience": args.eval_patience,
            "min_survival_rate": args.min_survival_rate,
            "min_locomotion_rate": args.min_locomotion_rate,
            "best_model_path": (
                str(checkpoint_callback.best_model_out.with_suffix(".zip"))
                if checkpoint_callback is not None
                else None
            ),
            "best_score": (
                checkpoint_callback.best_score if checkpoint_callback is not None else None
            ),
            "stopped_early": (
                checkpoint_callback.stopped_early
                if checkpoint_callback is not None
                else False
            ),
        },
        "disturbance": {
            "force_scale": args.disturbance_force_scale,
            "start_step": args.disturbance_start_step,
            "curriculum_start": args.disturbance_curriculum_start,
            "interval_steps": args.disturbance_interval_steps,
            "duration_steps": args.disturbance_duration_steps,
        },
        "evaluation": evaluation_summary,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
