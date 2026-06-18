from humanoid_rl.evaluate_reference_gait import count_support_alternations


def test_count_support_alternations_ignores_double_support_between_steps() -> None:
    contacts = [
        (1.0, 1.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
        (1.0, 1.0),
        (1.0, 0.0),
    ]

    assert count_support_alternations(contacts) == 2


def test_count_support_alternations_rejects_repeated_same_side_support() -> None:
    contacts = [(1.0, 0.0), (1.0, 1.0), (1.0, 0.0)]

    assert count_support_alternations(contacts) == 0
