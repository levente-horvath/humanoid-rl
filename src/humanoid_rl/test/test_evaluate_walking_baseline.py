from __future__ import annotations

from pathlib import Path

import pytest

from humanoid_rl.evaluate_walking_baseline import (
    build_walking_baseline_summary,
    criteria_results,
    parse_command_pair,
)


def test_parse_command_pair_accepts_numeric_pairs() -> None:
    assert parse_command_pair("0.15,-0.2") == (0.15, -0.2)


def test_parse_command_pair_rejects_invalid_value() -> None:
    with pytest.raises(ValueError, match="Invalid command pair"):
        parse_command_pair("0.1")


def test_criteria_results_flags_threshold_failures() -> None:
    summary = {
        "success_rate": 0.7,
        "fall_rate": 0.3,
        "mean_steps_executed": 750.0,
        "tracking_success_rate": 0.6,
        "mean_abs_velocity_error": 0.1,
        "mean_abs_yaw_rate_error": 0.1,
    }

    checks = criteria_results(
        summary,
        {
            "min_success_rate": 0.8,
            "max_fall_rate": 0.2,
            "min_mean_steps_executed": 700.0,
            "min_tracking_success_rate": 0.7,
            "max_mean_abs_velocity_error": 0.12,
            "max_mean_abs_yaw_rate_error": 0.2,
        },
    )

    assert checks == {
        "success_rate": False,
        "fall_rate": False,
        "mean_steps_executed": True,
        "tracking_success_rate": False,
        "mean_abs_velocity_error": True,
        "mean_abs_yaw_rate_error": True,
    }


def test_build_walking_baseline_summary_aggregates_command_results(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_evaluate_model_path(**kwargs):
        command_x = kwargs["command_x"]
        return {
            "model_path": str(kwargs["model_path"]),
            "success_rate": 0.9 if command_x <= 0.1 else 0.5,
            "fall_rate": 0.1 if command_x <= 0.1 else 0.5,
            "mean_steps_executed": 900.0,
            "tracking_success_rate": 0.9 if command_x <= 0.1 else 0.4,
            "mean_abs_velocity_error": 0.05 if command_x <= 0.1 else 0.16,
            "mean_abs_yaw_rate_error": 0.1,
        }

    monkeypatch.setattr(
        "humanoid_rl.evaluate_walking_baseline.evaluate_model_path",
        _fake_evaluate_model_path,
    )

    summary = build_walking_baseline_summary(
        model_path=Path("/tmp/policy.zip"),
        command_sweep=[(0.0, 0.0), (0.2, 0.0)],
        episodes=4,
        seed=3,
        max_steps=1000,
    )

    assert summary["overall_pass"] is False
    assert summary["cross_simulator_playback_ready"] is False
    assert len(summary["command_results"]) == 2
    assert summary["command_results"][0]["passed"] is True
    assert summary["command_results"][1]["passed"] is False
