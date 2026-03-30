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
    scripts_dir.mkdir(parents=True)
    log_path = repo_root / "stub_calls.jsonl"

    source_script = Path(__file__).resolve().parents[3] / "scripts" / "run_full_training.sh"
    shutil.copy2(source_script, scripts_dir / "run_full_training.sh")
    (scripts_dir / "run_full_training.sh").chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

    stub_prefix = """#!/usr/bin/env bash
set -euo pipefail

LOG_PATH="${STUB_LOG:?}"
name="$(basename "$0")"

python3 - "$LOG_PATH" "$name" "$@" <<'PY'
import json
import sys
from pathlib import Path

log_path = Path(sys.argv[1])
record = {"script": sys.argv[2], "args": sys.argv[3:]}
with log_path.open("a", encoding="utf-8") as handle:
    handle.write(json.dumps(record) + "\\n")
PY
"""

    passthrough_script = stub_prefix + "\n"

    source_env_script = """
#!/usr/bin/env bash
export VIRTUAL_ENV="${VIRTUAL_ENV:-/tmp/stub-venv}"
"""

    pytest_script = stub_prefix + "\n"

    train_script = stub_prefix + """
run_root=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      run_root="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

mkdir -p "${run_root}/checkpoints" "${run_root}/plots"
printf '{"model_path": "%s/model.zip"}\n' "$run_root" > "${run_root}/best_checkpoint.json"
printf '{"overall_pass": true}\n' > "${run_root}/walking_baseline_summary.json"
printf 'stub model\n' > "${run_root}/model.zip"
"""

    plot_script = stub_prefix + """
run_root=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --run-root)
      run_root="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

mkdir -p "${run_root}/plots"
printf 'plot\n' > "${run_root}/plots/training_summary.txt"
"""

    _write_executable(scripts_dir / "verify_stack.sh", passthrough_script)
    _write_executable(scripts_dir / "train_locomotion_baseline.sh", train_script)
    _write_executable(scripts_dir / "plot_training_run.sh", plot_script)
    _write_executable(scripts_dir / "pytest", pytest_script)
    _write_executable(scripts_dir / "source_env.sh", source_env_script)

    return repo_root, log_path


def _run_full_training_script(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["STUB_LOG"] = str(repo_root / "stub_calls.jsonl")
    env["PATH"] = f"{repo_root / 'scripts'}:{env['PATH']}"
    return subprocess.run(
        [str(repo_root / "scripts" / "run_full_training.sh"), *args],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_run_full_training_runs_verify_tests_train_and_plots(tmp_path: Path) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)
    run_root = repo_root / "artifacts" / "full_training_run"

    completed = _run_full_training_script(repo_root, "--run-root", str(run_root), "--seed", "7")

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [call["script"] for call in calls] == [
        "verify_stack.sh",
        "pytest",
        "train_locomotion_baseline.sh",
        "plot_training_run.sh",
    ]
    assert (run_root / "best_checkpoint.json").is_file()
    assert (run_root / "walking_baseline_summary.json").is_file()
    assert (run_root / "plots" / "training_summary.txt").is_file()


def test_run_full_training_supports_skip_flags(tmp_path: Path) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)

    completed = _run_full_training_script(
        repo_root,
        "--skip-verify",
        "--skip-tests",
        "--skip-plots",
    )

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [call["script"] for call in calls] == [
        "train_locomotion_baseline.sh",
    ]


def test_run_full_training_forwards_training_arguments(tmp_path: Path) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)

    completed = _run_full_training_script(
        repo_root,
        "--run-root",
        str(repo_root / "artifacts" / "custom"),
        "--total-timesteps",
        "1234",
        "--checkpoint-interval",
        "4321",
        "--skip-smoke",
        "--smoke-steps",
        "77",
    )

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    train_args = next(call["args"] for call in calls if call["script"] == "train_locomotion_baseline.sh")
    assert train_args[train_args.index("--total-timesteps") + 1] == "1234"
    assert train_args[train_args.index("--checkpoint-interval") + 1] == "4321"
    assert "--skip-smoke" in train_args
    assert train_args[train_args.index("--smoke-steps") + 1] == "77"


def test_run_full_training_rejects_missing_option_value(tmp_path: Path) -> None:
    repo_root, _ = _make_stub_repo(tmp_path)

    completed = _run_full_training_script(repo_root, "--seed")

    assert completed.returncode != 0
    assert "Missing value for --seed" in completed.stderr
