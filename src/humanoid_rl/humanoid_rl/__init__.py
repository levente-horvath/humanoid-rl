from __future__ import annotations

__all__ = ["HumanoidStandEnv"]


def __getattr__(name: str):
    if name == "HumanoidStandEnv":
        from humanoid_rl.env import HumanoidStandEnv

        return HumanoidStandEnv
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
