from __future__ import annotations

import pytest

from humanoid_rl.select_best_checkpoint import rank_key, select_best_checkpoint


def test_rank_key_prefers_success_then_low_fall_then_steps_then_reward() -> None:
    weaker = {
        "success_rate": 0.0,
        "fall_rate": 1.0,
        "mean_steps_executed": 150.0,
        "mean_total_reward": 500.0,
    }
    stronger = {
        "success_rate": 0.5,
        "fall_rate": 0.5,
        "mean_steps_executed": 220.0,
        "mean_total_reward": 700.0,
    }

    assert rank_key(stronger) < rank_key(weaker)


def test_select_best_checkpoint_returns_best_ranked_summary() -> None:
    rankings = [
        {
            "model_path": "/tmp/a.zip",
            "success_rate": 0.0,
            "fall_rate": 1.0,
            "mean_steps_executed": 120.0,
            "mean_total_reward": 450.0,
        },
        {
            "model_path": "/tmp/b.zip",
            "success_rate": 0.4,
            "fall_rate": 0.6,
            "mean_steps_executed": 180.0,
            "mean_total_reward": 600.0,
        },
    ]

    best = select_best_checkpoint(rankings)
    assert best["model_path"] == "/tmp/b.zip"


def test_select_best_checkpoint_rejects_empty_rankings() -> None:
    with pytest.raises(ValueError, match="rankings must not be empty"):
        select_best_checkpoint([])
