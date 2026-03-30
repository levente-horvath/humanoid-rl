from __future__ import annotations

import json
from pathlib import Path


def resolve_policy_checkpoint_path(
    *,
    policy_model_path: str,
    policy_manifest_path: str,
) -> Path:
    model_path = policy_model_path.strip()
    if model_path:
        return Path(model_path)

    manifest_path = policy_manifest_path.strip()
    if not manifest_path:
        raise ValueError(
            "policy_model_path or policy_manifest_path must be set when policy_mode=learned"
        )

    manifest_file = Path(manifest_path)
    if not manifest_file.exists():
        raise FileNotFoundError(f"Policy manifest not found: {manifest_file}")

    payload = json.loads(manifest_file.read_text())
    resolved_model_path = str(payload.get("model_path", "")).strip()
    if not resolved_model_path:
        raise ValueError(f"Policy manifest is missing 'model_path': {manifest_file}")
    return Path(resolved_model_path)
