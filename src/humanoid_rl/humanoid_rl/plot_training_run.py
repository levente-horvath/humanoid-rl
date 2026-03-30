import argparse
import json
import re
from pathlib import Path


TIMESTEP_PATTERN = re.compile(r"ppo_step_(\d+)_steps\.zip$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate PNG plots for a standing-baseline training run."
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        required=True,
        help="Run directory containing checkpoint_rankings.json and evaluation_summary.json.",
    )
    parser.add_argument(
        "--plots-dir",
        type=Path,
        default=None,
        help="Optional output directory for generated plots. Defaults to <run-root>/plots.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Number of top checkpoints to include in the ranking bar chart.",
    )
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise SystemExit(f"Required JSON file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _extract_timestep(model_path: str) -> int:
    match = TIMESTEP_PATTERN.search(Path(model_path).name)
    if match is None:
        raise ValueError(f"Could not extract checkpoint timestep from {model_path}")
    return int(match.group(1))


def _sorted_checkpoint_rows(rankings_payload: dict[str, object]) -> list[dict[str, object]]:
    rows = list(rankings_payload["ranked_checkpoints"])
    rows.sort(key=lambda row: _extract_timestep(str(row["model_path"])))
    return rows


def main() -> None:
    args = parse_args()

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit(
            "matplotlib is required to generate training plots. Install it in .venv first."
        ) from exc

    run_root = args.run_root.resolve()
    plots_dir = (args.plots_dir or (run_root / "plots")).resolve()
    plots_dir.mkdir(parents=True, exist_ok=True)

    rankings_payload = _load_json(run_root / "checkpoint_rankings.json")
    evaluation_summary = _load_json(run_root / "evaluation_summary.json")
    best_checkpoint = _load_json(run_root / "best_checkpoint.json")

    checkpoint_rows = _sorted_checkpoint_rows(rankings_payload)
    timesteps = [_extract_timestep(str(row["model_path"])) for row in checkpoint_rows]
    mean_rewards = [float(row["mean_total_reward"]) for row in checkpoint_rows]
    mean_steps = [float(row["mean_steps_executed"]) for row in checkpoint_rows]
    mean_heights = [float(row["mean_final_torso_height"]) for row in checkpoint_rows]
    mean_upright = [float(row["mean_final_upright_cosine"]) for row in checkpoint_rows]
    success_rates = [float(row["success_rate"]) for row in checkpoint_rows]
    fall_rates = [float(row["fall_rate"]) for row in checkpoint_rows]

    best_model_path = str(best_checkpoint["model_path"])
    best_timestep = _extract_timestep(best_model_path)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    metric_plots = [
        ("Mean Reward", mean_rewards, "mean_total_reward"),
        ("Mean Steps", mean_steps, "mean_steps_executed"),
        ("Final Torso Height", mean_heights, "mean_final_torso_height"),
        ("Final Upright Cosine", mean_upright, "mean_final_upright_cosine"),
    ]
    for axis, (title, values, eval_key) in zip(axes.flat, metric_plots):
        axis.plot(timesteps, values, marker="o", linewidth=1.8, color="#005f73")
        axis.axvline(best_timestep, linestyle="--", linewidth=1.2, color="#bb3e03")
        axis.axhline(
            float(evaluation_summary[eval_key]),
            linestyle=":",
            linewidth=1.2,
            color="#9b2226",
        )
        axis.set_title(title)
        axis.set_xlabel("Training Timestep")
        axis.grid(alpha=0.3)
    axes[0, 0].set_ylabel("Reward")
    axes[0, 1].set_ylabel("Steps")
    axes[1, 0].set_ylabel("Meters")
    axes[1, 1].set_ylabel("Cosine")
    fig.suptitle("Standing Baseline Checkpoint Metrics")
    metrics_path = plots_dir / "checkpoint_metrics.png"
    fig.savefig(metrics_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True, sharex=True)
    axes[0].plot(timesteps, success_rates, marker="o", linewidth=1.8, color="#0a9396")
    axes[0].axvline(best_timestep, linestyle="--", linewidth=1.2, color="#bb3e03")
    axes[0].axhline(
        float(evaluation_summary["success_rate"]),
        linestyle=":",
        linewidth=1.2,
        color="#9b2226",
    )
    axes[0].set_title("Success Rate")
    axes[0].set_ylabel("Rate")
    axes[0].grid(alpha=0.3)

    axes[1].plot(timesteps, fall_rates, marker="o", linewidth=1.8, color="#ae2012")
    axes[1].axvline(best_timestep, linestyle="--", linewidth=1.2, color="#bb3e03")
    axes[1].axhline(
        float(evaluation_summary["fall_rate"]),
        linestyle=":",
        linewidth=1.2,
        color="#9b2226",
    )
    axes[1].set_title("Fall Rate")
    axes[1].set_xlabel("Training Timestep")
    axes[1].set_ylabel("Rate")
    axes[1].grid(alpha=0.3)
    fig.suptitle("Standing Baseline Outcome Rates")
    rates_path = plots_dir / "checkpoint_rates.png"
    fig.savefig(rates_path, dpi=160)
    plt.close(fig)

    top_rows = sorted(
        checkpoint_rows,
        key=lambda row: (
            -float(row["success_rate"]),
            float(row["fall_rate"]),
            -float(row["mean_steps_executed"]),
            -float(row["mean_total_reward"]),
        ),
    )[: max(1, args.top_k)]
    labels = [Path(str(row["model_path"])).stem for row in reversed(top_rows)]
    top_rewards = [float(row["mean_total_reward"]) for row in reversed(top_rows)]

    fig, axis = plt.subplots(figsize=(12, 6), constrained_layout=True)
    axis.barh(labels, top_rewards, color="#94d2bd")
    axis.set_title("Top Checkpoints by Ranking")
    axis.set_xlabel("Mean Total Reward")
    axis.grid(axis="x", alpha=0.3)
    ranking_path = plots_dir / "checkpoint_ranking.png"
    fig.savefig(ranking_path, dpi=160)
    plt.close(fig)

    payload = {
        "run_root": str(run_root),
        "plots_dir": str(plots_dir),
        "best_checkpoint": best_model_path,
        "plot_files": [
            str(metrics_path),
            str(rates_path),
            str(ranking_path),
        ],
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
