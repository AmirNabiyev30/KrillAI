"""Plots for training curves, reward diagnostics and evaluation results."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

TIER_COLORS = {
    "Krillions (100 pts)": "#FFD700",
    "Deep Cuts (85 pts)": "#800080",
    "Rares (60 pts)": "#FF0000",
    "Schoolers (30 pts)": "#0000FF",
    "Planktons (10 pts)": "#808080",
    "Misc (>0 pts)": "#008000",
    "Misses": "#000000",
}


def plot_sft_curves(log_history: list[dict]) -> None:
    """Plot training and validation loss from an SFT trainer's log history."""
    train_logs = [log for log in log_history if "loss" in log]
    eval_logs = [log for log in log_history if "eval_loss" in log]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot([log["step"] for log in train_logs], [log["loss"] for log in train_logs])
    axes[0].set_title("SFT Training Loss", fontweight="bold")
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    if eval_logs:
        axes[1].plot(
            [log["step"] for log in eval_logs],
            [log["eval_loss"] for log in eval_logs],
            marker="o",
        )
    else:
        axes[1].text(0.5, 0.5, "No validation logs found", ha="center", va="center", color="gray")
    axes[1].set_title("SFT Validation Loss", fontweight="bold")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


def _reward_key(rows: list[dict]) -> str | None:
    keys = set().union(*(row.keys() for row in rows))
    if "reward" in keys:
        return "reward"
    return next(
        (key for key in sorted(keys) if key.startswith("rewards/") and key.endswith("/mean")),
        None,
    )


def plot_grpo_curves(log_history: list[dict]) -> None:
    """Plot GRPO loss and mean reward from `trainer.state.log_history`."""
    rows = [log for log in log_history if "loss" in log]
    steps = [row["step"] for row in rows]

    reward_key = _reward_key(rows)

    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    axes[0].plot(steps, [row["loss"] for row in rows], color="#1f77b4", linewidth=2, label="GRPO Loss")
    axes[0].set_title("GRPO Training Loss", fontweight="bold")
    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.6)
    axes[0].legend()

    if reward_key is not None:
        reward_rows = [row for row in rows if row.get(reward_key) is not None]
        axes[1].plot(
            [row["step"] for row in reward_rows],
            [row[reward_key] for row in reward_rows],
            color="#2ca02c",
            linewidth=2,
            label="Mean Reward",
        )
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "No reward metrics in log history", ha="center", va="center", color="gray")
    axes[1].set_title("Mean Reward", fontweight="bold")
    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("Reward Score")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


def plot_reward_diagnostics(diagnostics) -> None:
    """Plot positive-answer rate and best reward per group collected during GRPO."""
    calls = range(1, len(diagnostics.positive_reward_fraction) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(calls, diagnostics.positive_reward_fraction, color="#ff7f0e")
    axes[0].set_title("Positive Reward Fraction", fontweight="bold")
    axes[0].set_xlabel("Reward Call")
    axes[0].set_ylabel("Fraction of Known Answers")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(calls, diagnostics.best_reward_per_group, color="#9467bd")
    axes[1].set_title("Best Reward per Group", fontweight="bold")
    axes[1].set_xlabel("Reward Call")
    axes[1].set_ylabel("Mean of Group Max Rewards")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


def plot_scores(df: pd.DataFrame) -> None:
    """Line plot of the Total Score for each model column."""
    models = [column for column in df.columns if column != "Metric"]
    total_row = df.loc[df["Metric"] == "Total Score"].iloc[0]
    scores = [total_row[model] for model in models]

    plt.figure(figsize=(10, 5))
    plt.plot(models, scores, color="#17becf", marker="o", linewidth=3, markersize=10, label="Total Score")
    plt.xlabel("Evaluated Models", fontsize=12, fontweight="bold")
    plt.ylabel("Total Evaluation Score", fontsize=12)
    plt.title("Total Evaluation Score by Model", fontsize=14, fontweight="bold")
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.show()


def plot_answer_counts(df: pd.DataFrame) -> None:
    """Stacked bar chart of rarity-tier counts for each model."""
    tier_df = df.loc[df["Metric"] != "Total Score"]
    models = [column for column in df.columns if column != "Metric"]
    categories = tier_df["Metric"].tolist()
    colors = [TIER_COLORS.get(category, "#CCCCCC") for category in categories]

    plt.figure(figsize=(12, 7))
    bottom = np.zeros(len(models))
    for color, (_, row) in zip(colors, tier_df.iterrows()):
        values = row[models].astype(float).to_numpy()
        plt.bar(models, values, bottom=bottom, label=row["Metric"], color=color, edgecolor="white", width=0.6)
        bottom += values

    plt.xlabel("Evaluated Models", fontsize=12, fontweight="bold")
    plt.ylabel("Answer Count", fontsize=12)
    plt.title("Answer Distribution by Rarity Tier", fontsize=14, fontweight="bold")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), borderaxespad=0.0)
    plt.grid(axis="y", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.show()
