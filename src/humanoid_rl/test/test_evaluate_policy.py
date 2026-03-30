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
        },
        {
            "steps_executed": 40,
            "terminated": True,
            "truncated": False,
            "total_reward": 80.0,
            "final_torso_height": 0.61,
            "final_upright_cosine": 0.42,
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


def test_summarize_episodes_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="episodes must not be empty"):
        summarize_episodes(
            [],
            model_path=Path("/tmp/policy.zip"),
            deterministic=True,
            sample_command=False,
            max_steps=100,
        )
