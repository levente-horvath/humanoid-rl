from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from pathlib import Path


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def _make_stub_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo_root = tmp_path / "repo"
    scripts_dir = repo_root / "scripts"
    locomotion_dir = repo_root / "artifacts" / "locomotion_baseline"
    scripts_dir.mkdir(parents=True)
    locomotion_dir.mkdir(parents=True)
    log_path = repo_root / "stub_calls.jsonl"

    source_script = (
        Path(__file__).resolve().parents[3] / "scripts" / "run_walking_best_checkpoint_in_gazebo.sh"
    )
    shutil.copy2(source_script, scripts_dir / "run_walking_best_checkpoint_in_gazebo.sh")
    (scripts_dir / "run_walking_best_checkpoint_in_gazebo.sh").chmod(
        stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR
    )

    (locomotion_dir / "best_checkpoint.json").write_text(
        json.dumps({"model_path": "/tmp/stub-best.zip"}),
        encoding="utf-8",
    )

    runner_script = """#!/usr/bin/env bash
set -euo pipefail

python3 - "$STUB_LOG" "$0" "$@" <<'PY'
import json
import sys
from pathlib import Path

record = {"script": Path(sys.argv[2]).name, "args": sys.argv[3:]}
with Path(sys.argv[1]).open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(record) + "\\n")
PY
"""
    _write_executable(scripts_dir / "run_sim_with_policy.sh", runner_script)

    return repo_root, log_path


def _run_script(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["STUB_LOG"] = str(repo_root / "stub_calls.jsonl")
    return subprocess.run(
        [str(repo_root / "scripts" / "run_walking_best_checkpoint_in_gazebo.sh"), *args],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_run_walking_best_checkpoint_uses_locomotion_manifest_and_fixed_command(
    tmp_path: Path,
) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)

    completed = _run_script(repo_root)

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [call["script"] for call in calls] == ["run_sim_with_policy.sh"]
    args = calls[0]["args"]
    assert "policy_mode:=learned" in args
    assert (
        f"policy_manifest_path:={repo_root / 'artifacts' / 'locomotion_baseline' / 'best_checkpoint.json'}"
        in args
    )
    assert "publish_command:=true" in args
    assert "command_x:=0.15" in args
    assert "command_yaw:=0.0" in args


def test_run_walking_best_checkpoint_forwards_custom_command_and_launch_args(
    tmp_path: Path,
) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)

    completed = _run_script(
        repo_root,
        "--command-x",
        "0.2",
        "--command-yaw",
        "-0.1",
        "--",
        "use_sim_time:=true",
    )

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    args = calls[0]["args"]
    assert "command_x:=0.2" in args
    assert "command_yaw:=-0.1" in args
    assert "use_sim_time:=true" in args


def test_run_walking_best_checkpoint_rejects_missing_option_value(tmp_path: Path) -> None:
    repo_root, _ = _make_stub_repo(tmp_path)

    completed = _run_script(repo_root, "--command-x")

    assert completed.returncode != 0
    assert "Missing value for --command-x" in completed.stderr
