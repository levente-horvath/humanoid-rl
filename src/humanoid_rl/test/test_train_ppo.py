from humanoid_rl.train_ppo import checkpoint_score


def _summary(**overrides: float) -> dict[str, object]:
    summary: dict[str, object] = {
        "task_success_rate": 0.0,
        "success_rate": 1.0,
        "locomotion_success_rate": 1.0,
        "tracking_success_rate": 0.0,
        "mean_forward_velocity": 0.01,
        "mean_velocity_tracking_error": 0.05,
        "mean_abs_velocity_error": 0.05,
        "mean_lateral_displacement": 0.02,
    }
    summary.update(overrides)
    return summary


def test_checkpoint_score_prioritizes_walking_gates() -> None:
    walking = checkpoint_score(_summary())
    planted = checkpoint_score(_summary(locomotion_success_rate=0.0))
    fallen = checkpoint_score(_summary(success_rate=0.0))

    assert walking > planted > fallen


def test_checkpoint_score_uses_velocity_after_gates_match() -> None:
    faster = checkpoint_score(
        _summary(mean_forward_velocity=0.02, mean_velocity_tracking_error=0.04)
    )
    slower = checkpoint_score(
        _summary(mean_forward_velocity=0.01, mean_velocity_tracking_error=0.05)
    )

    assert faster > slower
