import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from humanoid_rl.env import HumanoidStandEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the phase reference using zero residual policy actions."
    )
    parser.add_argument("--steps", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--command-x", type=float, default=0.03)
    parser.add_argument("--gait-period", type=float, default=0.75)
    parser.add_argument("--step-length", type=float, default=0.08)
    parser.add_argument("--step-height", type=float, default=0.025)
    parser.add_argument("--stance-roll", type=float, default=0.01)
    parser.add_argument("--lateral-amplitude", type=float, default=0.0294)
    parser.add_argument("--lateral-kp", type=float, default=0.688)
    parser.add_argument("--lateral-kd", type=float, default=0.0196)
    parser.add_argument("--lateral-correction-limit", type=float, default=0.0684)
    parser.add_argument("--forward-lean", type=float, default=0.01)
    parser.add_argument("--forward-velocity-kp", type=float, default=0.05)
    parser.add_argument("--forward-lean-limit", type=float, default=0.03)
    parser.add_argument("--startup-steps", type=int, default=25)
    parser.add_argument("--startup-max-steps", type=int, default=200)
    parser.add_argument("--startup-ramp-steps", type=int, default=5)
    parser.add_argument("--start-phase", type=float, default=1.5 * np.pi)
    parser.add_argument("--action-blend", type=float, default=0.2526)
    parser.add_argument("--arm-amplitude", type=float, default=0.0)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args()


def count_support_alternations(contacts: list[tuple[float, float]]) -> int:
    support_sides = [
        0 if contact == (0.0, 1.0) else 1
        for contact in contacts
        if contact in ((0.0, 1.0), (1.0, 0.0))
    ]
    compressed = [
        side
        for index, side in enumerate(support_sides)
        if index == 0 or side != support_sides[index - 1]
    ]
    return max(0, len(compressed) - 1)


def main() -> None:
    args = parse_args()
    env = HumanoidStandEnv(
        reset_noise_scale=0.0,
        base_xy_noise_scale=0.0,
        base_tilt_noise_scale=0.0,
        push_velocity_scale=0.0,
        gait_period=args.gait_period,
        gait_step_length=args.step_length,
        gait_step_height=args.step_height,
        gait_stance_roll=args.stance_roll,
        gait_lateral_amplitude=args.lateral_amplitude,
        gait_lateral_kp=args.lateral_kp,
        gait_lateral_kd=args.lateral_kd,
        gait_lateral_correction_limit=args.lateral_correction_limit,
        gait_forward_lean=args.forward_lean,
        gait_forward_velocity_kp=args.forward_velocity_kp,
        gait_forward_lean_limit=args.forward_lean_limit,
        gait_startup_steps=args.startup_steps,
        gait_startup_max_steps=args.startup_max_steps,
        gait_startup_ramp_steps=args.startup_ramp_steps,
        gait_start_phase=args.start_phase,
        gait_arm_amplitude=args.arm_amplitude,
        action_blend=args.action_blend,
        max_episode_steps=args.steps,
    )
    observation, info = env.reset(
        seed=args.seed,
        options={"command": np.array([args.command_x, 0.0], dtype=np.float64)},
    )
    contacts: list[tuple[float, float]] = []
    max_foot_heights = np.asarray(info["foot_heights"], dtype=np.float64)
    terminated = False
    truncated = False

    while not terminated and not truncated:
        observation, _, terminated, truncated, info = env.step(
            np.zeros(env.action_space.shape, dtype=np.float64)
        )
        contacts.append(tuple(info["foot_contacts"]))
        max_foot_heights = np.maximum(max_foot_heights, info["foot_heights"])

    contact_counts = Counter(contacts)
    second_half_contacts = contacts[len(contacts) // 2 :]
    second_half_counts = Counter(second_half_contacts)
    payload = {
        "steps_executed": info["step_count"],
        "terminated": terminated,
        "truncated": truncated,
        "support_alternations": count_support_alternations(contacts),
        "second_half_support_alternations": count_support_alternations(second_half_contacts),
        "single_support_steps": contact_counts[(1.0, 0.0)]
        + contact_counts[(0.0, 1.0)],
        "left_only_support_steps": contact_counts[(1.0, 0.0)],
        "right_only_support_steps": contact_counts[(0.0, 1.0)],
        "second_half_single_support_steps": second_half_counts[(1.0, 0.0)]
        + second_half_counts[(0.0, 1.0)],
        "max_foot_heights": max_foot_heights.tolist(),
        "forward_distance": info["forward_distance"],
        "mean_forward_velocity": info["mean_forward_velocity"],
        "mean_abs_velocity_error": info["mean_abs_velocity_error"],
        "lateral_displacement": info["lateral_displacement"],
        "final_torso_height": info["torso_height"],
        "final_upright_cosine": info["upright_cosine"],
        "reference": {
            "command_x": args.command_x,
            "gait_period": args.gait_period,
            "step_length": args.step_length,
            "step_height": args.step_height,
            "lateral_amplitude": args.lateral_amplitude,
            "lateral_kp": args.lateral_kp,
            "lateral_kd": args.lateral_kd,
            "lateral_correction_limit": args.lateral_correction_limit,
            "forward_lean": args.forward_lean,
            "startup_steps": args.startup_steps,
            "startup_max_steps": args.startup_max_steps,
            "startup_ramp_steps": args.startup_ramp_steps,
            "start_phase": args.start_phase,
            "arm_amplitude": args.arm_amplitude,
            "action_blend": args.action_blend,
        },
    }
    env.close()

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
