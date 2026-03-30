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

    source_script = Path(__file__).resolve().parents[3] / "scripts" / "train_locomotion_baseline.sh"
    shutil.copy2(source_script, scripts_dir / "train_locomotion_baseline.sh")
    (scripts_dir / "train_locomotion_baseline.sh").chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)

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

    smoke_script = stub_prefix + """
trace_json=""
final_observation=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --trace-json)
      trace_json="$2"
      shift 2
      ;;
    --dump-final-observation)
      final_observation="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

mkdir -p "$(dirname "$trace_json")"
printf '{\"steps\": 1}\\n' > "$trace_json"
printf '[0.0]\\n' > "$final_observation"
"""

    ppo_script = stub_prefix + """
model_out=""
checkpoint_dir=""
eval_summary_json=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model-out)
      model_out="$2"
      shift 2
      ;;
    --checkpoint-dir)
      checkpoint_dir="$2"
      shift 2
      ;;
    --eval-summary-json)
      eval_summary_json="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

mkdir -p "$checkpoint_dir"
printf 'stub model\\n' > "${model_out}.zip"
printf 'stub checkpoint\\n' > "${checkpoint_dir}/ppo_step_10000_steps.zip"
printf '{\"success_rate\": 0.9}\\n' > "$eval_summary_json"
"""

    select_script = stub_prefix + """
best_json=""
ranking_json=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --best-json)
      best_json="$2"
      shift 2
      ;;
    --ranking-json)
      ranking_json="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

printf '{\"model_path\": \"/tmp/stub-best.zip\"}\\n' > "$best_json"
printf '[]\\n' > "$ranking_json"
"""

    walking_eval_script = stub_prefix + """
summary_json=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --summary-json)
      summary_json="$2"
      shift 2
      ;;
    *)
      shift
      ;;
  esac
done

printf '{\"overall_pass\": true}\\n' > "$summary_json"
"""

    _write_executable(scripts_dir / "run_phase3_smoke.sh", smoke_script)
    _write_executable(scripts_dir / "run_phase3_ppo.sh", ppo_script)
    _write_executable(scripts_dir / "select_best_checkpoint.sh", select_script)
    _write_executable(scripts_dir / "evaluate_walking_baseline.sh", walking_eval_script)

    return repo_root, log_path


def _run_locomotion_script(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["STUB_LOG"] = str(repo_root / "stub_calls.jsonl")
    return subprocess.run(
        [str(repo_root / "scripts" / "train_locomotion_baseline.sh"), *args],
        cwd=repo_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_train_locomotion_baseline_runs_full_workflow(tmp_path: Path) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)
    run_root = repo_root / "artifacts" / "locomotion_baseline"

    completed = _run_locomotion_script(repo_root, "--run-root", str(run_root), "--seed", "7")

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [call["script"] for call in calls] == [
        "run_phase3_smoke.sh",
        "run_phase3_ppo.sh",
        "select_best_checkpoint.sh",
        "evaluate_walking_baseline.sh",
    ]
    assert (run_root / "smoke" / "trace.json").is_file()
    assert (run_root / "model.zip").is_file()
    assert (run_root / "evaluation_summary.json").is_file()
    assert (run_root / "best_checkpoint.json").is_file()
    assert (run_root / "checkpoint_rankings.json").is_file()
    assert (run_root / "success_criteria.json").is_file()
    assert (run_root / "walking_baseline_summary.json").is_file()


def test_train_locomotion_baseline_skip_smoke_avoids_smoke_helper(tmp_path: Path) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)

    completed = _run_locomotion_script(repo_root, "--skip-smoke")

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert [call["script"] for call in calls] == [
        "run_phase3_ppo.sh",
        "select_best_checkpoint.sh",
        "evaluate_walking_baseline.sh",
    ]


def test_train_locomotion_baseline_forwards_configurable_options(tmp_path: Path) -> None:
    repo_root, log_path = _make_stub_repo(tmp_path)

    completed = _run_locomotion_script(
        repo_root,
        "--smoke-steps",
        "42",
        "--smoke-policy",
        "random",
        "--select-episodes",
        "3",
        "--sweep-episodes",
        "4",
        "--checkpoint-interval",
        "2048",
        "--disable-command-curriculum",
    )

    assert completed.returncode == 0, completed.stderr
    calls = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    smoke_args = calls[0]["args"]
    ppo_args = calls[1]["args"]
    select_args = calls[2]["args"]
    walking_args = calls[3]["args"]
    assert smoke_args[smoke_args.index("--steps") + 1] == "42"
    assert smoke_args[smoke_args.index("--policy") + 1] == "random"
    assert ppo_args[ppo_args.index("--checkpoint-interval") + 1] == "2048"
    assert "--disable-command-curriculum" in ppo_args
    assert select_args[select_args.index("--episodes") + 1] == "3"
    assert walking_args[walking_args.index("--episodes") + 1] == "4"


def test_train_locomotion_baseline_rejects_missing_option_value(tmp_path: Path) -> None:
    repo_root, _ = _make_stub_repo(tmp_path)

    completed = _run_locomotion_script(repo_root, "--seed")

    assert completed.returncode != 0
    assert "Missing value for --seed" in completed.stderr


def test_train_locomotion_baseline_rejects_invalid_smoke_policy(tmp_path: Path) -> None:
    repo_root, _ = _make_stub_repo(tmp_path)

    completed = _run_locomotion_script(repo_root, "--smoke-policy", "bad")

    assert completed.returncode != 0
    assert "Unsupported --smoke-policy value: bad" in completed.stderr
