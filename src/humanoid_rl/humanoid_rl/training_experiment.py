from __future__ import annotations

from pathlib import Path


def checkpoint_path(checkpoint_dir: Path, timesteps: int) -> Path:
    return checkpoint_dir / f"ppo_step_{timesteps}_steps.zip"
