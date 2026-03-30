import json
from pathlib import Path

import pytest

from humanoid_policy.checkpoint_utils import resolve_policy_checkpoint_path


def test_resolve_policy_checkpoint_path_prefers_direct_model_path(tmp_path: Path) -> None:
    model_path = tmp_path / "model.zip"
    model_path.write_text("placeholder")

    resolved = resolve_policy_checkpoint_path(
        policy_model_path=str(model_path),
        policy_manifest_path="",
    )

    assert resolved == model_path


def test_resolve_policy_checkpoint_path_reads_best_checkpoint_manifest(tmp_path: Path) -> None:
    model_path = tmp_path / "model.zip"
    model_path.write_text("placeholder")
    manifest_path = tmp_path / "best_checkpoint.json"
    manifest_path.write_text(json.dumps({"model_path": str(model_path)}))

    resolved = resolve_policy_checkpoint_path(
        policy_model_path="",
        policy_manifest_path=str(manifest_path),
    )

    assert resolved == model_path


def test_resolve_policy_checkpoint_path_requires_model_source(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        resolve_policy_checkpoint_path(
            policy_model_path="",
            policy_manifest_path="",
        )


def test_resolve_policy_checkpoint_path_rejects_manifest_without_model_path(
    tmp_path: Path,
) -> None:
    manifest_path = tmp_path / "best_checkpoint.json"
    manifest_path.write_text(json.dumps({}))

    with pytest.raises(ValueError):
        resolve_policy_checkpoint_path(
            policy_model_path="",
            policy_manifest_path=str(manifest_path),
        )
