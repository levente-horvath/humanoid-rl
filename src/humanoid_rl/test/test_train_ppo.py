import pytest

from humanoid_rl.train_ppo import checkpoint_score, curriculum_progress, curriculum_value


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


def test_checkpoint_score_ignores_ballistic_velocity_from_falls() -> None:
    controlled = checkpoint_score(
        _summary(
            mean_forward_velocity=0.2,
            mean_surviving_forward_velocity=0.02,
            mean_surviving_velocity_tracking_error=0.04,
        )
    )
    ballistic = checkpoint_score(
        _summary(
            mean_forward_velocity=0.5,
            mean_surviving_forward_velocity=0.01,
            mean_surviving_velocity_tracking_error=0.05,
        )
    )

    assert controlled > ballistic


def test_checkpoint_score_requires_guardrails_before_task_optimization() -> None:
    feasible = checkpoint_score(
        _summary(
            success_rate=0.5,
            locomotion_success_rate=0.8,
            task_success_rate=0.1,
            mean_surviving_second_half_forward_velocity=0.01,
        )
    )
    unsafe = checkpoint_score(
        _summary(
            success_rate=0.45,
            locomotion_success_rate=1.0,
            task_success_rate=0.5,
            mean_surviving_second_half_forward_velocity=0.03,
        )
    )

    assert feasible > unsafe


def test_checkpoint_score_preserves_margin_above_guardrails() -> None:
    robust = checkpoint_score(
        _summary(
            success_rate=0.7,
            locomotion_success_rate=0.9,
            task_success_rate=0.2,
            mean_surviving_second_half_forward_velocity=0.01,
        )
    )
    marginal = checkpoint_score(
        _summary(
            success_rate=0.5,
            locomotion_success_rate=0.8,
            task_success_rate=0.2,
            mean_surviving_second_half_forward_velocity=0.01,
        )
    )

    assert robust > marginal


@pytest.mark.parametrize(
    ("training_progress", "expected"),
    [(0.0, 0.0), (0.25, 0.5), (0.5, 1.0), (0.75, 1.0)],
)
def test_reset_curriculum_reaches_target_early(
    training_progress: float, expected: float
) -> None:
    assert curriculum_progress(training_progress, 0.5) == expected


def test_command_curriculum_interpolates_then_holds_target() -> None:
    assert curriculum_value(0.01, 0.03, 0.0, 0.5) == pytest.approx(0.01)
    assert curriculum_value(0.01, 0.03, 0.25, 0.5) == pytest.approx(0.02)
    assert curriculum_value(0.01, 0.03, 0.75, 0.5) == pytest.approx(0.03)
