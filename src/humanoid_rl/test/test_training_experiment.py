from __future__ import annotations

from pathlib import Path

from humanoid_rl.training_experiment import checkpoint_path


def test_checkpoint_path_uses_stable_naming() -> None:
    path = checkpoint_path(Path("/tmp/checkpoints"), 2048)
    assert path == Path("/tmp/checkpoints/ppo_step_2048_steps.zip")
