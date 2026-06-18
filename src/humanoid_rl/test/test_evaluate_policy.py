from __future__ import annotations

from pathlib import Path

import pytest

from humanoid_rl.evaluate_policy import summarize_episodes


def test_summarize_episodes_aggregates_metrics() -> None:
    episodes = [
        {
            "steps_executed": 100,
            "terminated": False,
            "truncated": True,
            "total_reward": 250.0,
            "final_torso_height": 0.98,
            "final_upright_cosine": 0.99,
            "command": [0.2, 0.0],
            "forward_distance": 1.8,
            "lateral_displacement": 0.06,
            "mean_forward_velocity": 0.18,
            "second_half_forward_velocity": 0.16,
            "mean_abs_velocity_error": 0.04,
            "mean_abs_yaw_rate_error": 0.03,
            "second_half_support_alternations": 2,
            "second_half_single_support_steps": 20,
        },
        {
            "steps_executed": 40,
            "terminated": True,
            "truncated": False,
            "total_reward": 80.0,
            "final_torso_height": 0.61,
            "final_upright_cosine": 0.42,
            "command": [0.1, 0.2],
            "forward_distance": 0.2,
            "lateral_displacement": 0.18,
            "mean_forward_velocity": 0.05,
            "second_half_forward_velocity": 0.03,
            "mean_abs_velocity_error": 0.21,
            "mean_abs_yaw_rate_error": 0.24,
        },
    ]

    summary = summarize_episodes(
        episodes,
        model_path=Path("/tmp/policy.zip"),
        deterministic=True,
        sample_command=False,
        max_steps=100,
    )

    assert summary["episodes"] == 2
    assert summary["deterministic"] is True
    assert summary["sample_command"] is False
    assert summary["max_steps"] == 100
    assert summary["mean_total_reward"] == 165.0
    assert summary["mean_steps_executed"] == 70.0
    assert summary["fall_rate"] == 0.5
    assert summary["success_rate"] == 0.5
    assert summary["tracking_success_rate"] == 0.5
    assert summary["locomotion_success_rate"] == 0.5
    assert summary["task_success_rate"] == 0.5
    assert summary["mean_forward_distance"] == pytest.approx(1.0)
    assert summary["mean_lateral_displacement"] == pytest.approx(0.12)
    assert summary["mean_forward_velocity"] == pytest.approx(0.115)
    assert summary["mean_surviving_forward_distance"] == pytest.approx(1.8)
    assert summary["mean_surviving_forward_velocity"] == pytest.approx(0.18)
    assert summary["mean_second_half_forward_velocity"] == pytest.approx(0.095)
    assert summary["mean_surviving_second_half_forward_velocity"] == pytest.approx(0.16)
    assert summary["mean_surviving_velocity_tracking_error"] == pytest.approx(0.02)
    assert summary["mean_surviving_support_alternations"] == 0.0
    assert summary["mean_velocity_tracking_error"] == pytest.approx(0.035)
    assert summary["mean_abs_velocity_error"] == pytest.approx(0.125)
    assert summary["mean_abs_yaw_rate_error"] == pytest.approx(0.135)
    assert summary["mean_abs_command_x"] == pytest.approx(0.15)
    assert summary["mean_abs_command_yaw"] == pytest.approx(0.1)
    assert summary["mean_support_alternations"] == 0.0
    assert summary["mean_second_half_single_support_steps"] == 10.0


def test_summarize_episodes_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="episodes must not be empty"):
        summarize_episodes(
            [],
            model_path=Path("/tmp/policy.zip"),
            deterministic=True,
            sample_command=False,
            max_steps=100,
        )


def test_summarize_episodes_zeros_survivor_metrics_when_every_episode_falls() -> None:
    episode = {
        "steps_executed": 20,
        "terminated": True,
        "truncated": False,
        "total_reward": 10.0,
        "final_torso_height": 0.6,
        "final_upright_cosine": 0.5,
        "command": [0.1, 0.0],
        "forward_distance": 1.0,
        "mean_forward_velocity": 0.5,
    }

    summary = summarize_episodes(
        [episode],
        model_path=Path("/tmp/policy.zip"),
        deterministic=True,
        sample_command=False,
        max_steps=100,
    )

    assert summary["mean_surviving_forward_distance"] == 0.0
    assert summary["mean_surviving_forward_velocity"] == 0.0


def test_tracking_success_requires_movement_for_small_forward_command() -> None:
    episode = {
        "steps_executed": 100,
        "terminated": False,
        "truncated": True,
        "total_reward": 100.0,
        "final_torso_height": 0.91,
        "final_upright_cosine": 1.0,
        "command": [0.1, 0.0],
        "mean_abs_velocity_error": 0.08,
        "mean_abs_yaw_rate_error": 0.0,
    }

    summary = summarize_episodes(
        [episode],
        model_path=Path("/tmp/policy.zip"),
        deterministic=True,
        sample_command=False,
        max_steps=100,
    )

    assert summary["success_rate"] == 1.0
    assert summary["tracking_success_rate"] == 0.0
    assert summary["task_success_rate"] == 0.0


def test_walking_task_success_requires_late_support_changes() -> None:
    episode = {
        "steps_executed": 100,
        "terminated": False,
        "truncated": True,
        "total_reward": 100.0,
        "final_torso_height": 0.91,
        "final_upright_cosine": 1.0,
        "command": [0.06, 0.0],
        "mean_abs_velocity_error": 0.01,
        "mean_forward_velocity": 0.05,
        "mean_abs_yaw_rate_error": 0.0,
        "second_half_support_alternations": 0,
        "second_half_single_support_steps": 0,
    }

    summary = summarize_episodes(
        [episode],
        model_path=Path("/tmp/policy.zip"),
        deterministic=True,
        sample_command=False,
        max_steps=100,
    )

    assert summary["tracking_success_rate"] == 1.0
    assert summary["locomotion_success_rate"] == 0.0
    assert summary["task_success_rate"] == 0.0


def test_low_speed_command_still_requires_locomotion() -> None:
    episode = {
        "steps_executed": 100,
        "terminated": False,
        "truncated": True,
        "total_reward": 100.0,
        "final_torso_height": 0.91,
        "final_upright_cosine": 1.0,
        "command": [0.01, 0.0],
        "mean_abs_velocity_error": 0.001,
        "mean_forward_velocity": 0.009,
        "mean_abs_yaw_rate_error": 0.0,
        "second_half_support_alternations": 1,
        "second_half_single_support_steps": 10,
    }

    summary = summarize_episodes(
        [episode],
        model_path=Path("/tmp/policy.zip"),
        deterministic=True,
        sample_command=False,
        max_steps=100,
    )

    assert summary["tracking_success_rate"] == 1.0
    assert summary["locomotion_success_rate"] == 1.0
    assert summary["task_success_rate"] == 1.0
