"""Post-training analysis: GRPO log metrics and repeated-evaluation statistics."""

from __future__ import annotations

import re
from typing import Mapping

import numpy as np
import pandas as pd

GRPO_METRIC_COLUMNS = [
    "step",
    "mean_reward",
    "reward_std",
    "zero_variance_group_fraction",
    "reward_fn_mean",
    "reward_fn_std",
]


def grpo_metrics_to_dataframe(log_history: list[dict]) -> pd.DataFrame:
    """Extract per-step GRPO metrics from `trainer.state.log_history`."""

    def _first_key(log: dict, predicate) -> str | None:
        return next((key for key in log if predicate(key)), None)

    records = []
    for log in log_history:
        if "step" not in log:
            continue
        reward_fn_mean_key = _first_key(log, lambda k: k.startswith("rewards/") and k.endswith("/mean"))
        reward_fn_std_key = _first_key(log, lambda k: k.startswith("rewards/") and k.endswith("/std"))
        record = {
            "step": log["step"],
            "mean_reward": log.get("reward"),
            "reward_std": log.get("reward_std"),
            "zero_variance_group_fraction": log.get("frac_reward_zero_std"),
            "reward_fn_mean": log.get(reward_fn_mean_key) if reward_fn_mean_key else None,
            "reward_fn_std": log.get(reward_fn_std_key) if reward_fn_std_key else None,
        }
        if any(record[key] is not None for key in GRPO_METRIC_COLUMNS[1:]):
            records.append(record)

    df = pd.DataFrame(records, columns=GRPO_METRIC_COLUMNS)
    return df.dropna(how="all", subset=GRPO_METRIC_COLUMNS[1:]).reset_index(drop=True)


def _natural_key(name: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name)]


def _sorted_runs(runs: Mapping[str, pd.DataFrame]) -> list[pd.DataFrame]:
    return [runs[name] for name in sorted(runs, key=_natural_key)]


def summarize_runs(runs: Mapping[str, pd.DataFrame], decimals: int = 2) -> pd.DataFrame:
    """Mean of every metric across repeated evaluation runs."""
    dataframes = _sorted_runs(runs)
    if not dataframes:
        return pd.DataFrame(columns=["Metric"])
    stacked = pd.concat(dataframes, ignore_index=True)
    model_columns = [column for column in stacked.columns if column != "Metric"]
    summary = stacked.groupby("Metric", sort=False)[model_columns].mean().reset_index()
    summary[model_columns] = summary[model_columns].round(decimals)
    return summary


def best_runs(runs: Mapping[str, pd.DataFrame], lower_is_better: tuple[str, ...] = ("Misses",)) -> pd.DataFrame:
    """The best run for every metric/model pair, formatted as 'run_name (value)'."""
    run_names = sorted(runs, key=_natural_key)
    if not run_names:
        return pd.DataFrame()
    first = runs[run_names[0]]
    metrics = first["Metric"].tolist()
    models = [column for column in first.columns if column != "Metric"]

    records = []
    for metric in metrics:
        row = {"Metric": metric}
        minimize = metric in lower_is_better
        for model in models:
            best_value = best_run = None
            for run_name in run_names:
                df_run = runs[run_name]
                if model not in df_run.columns:
                    continue
                value = df_run.loc[df_run["Metric"] == metric, model].iloc[0]
                if best_value is None or (value < best_value if minimize else value > best_value):
                    best_value, best_run = value, run_name
            row[f"{model} (Best Run)"] = f"{best_run} ({best_value:g})" if best_run else None
        records.append(row)
    return pd.DataFrame(records)


def score_statistics(
    runs: Mapping[str, pd.DataFrame],
    thresholds: tuple[int, ...] = (2800, 3000),
    percentile: float = 90,
) -> pd.DataFrame:
    """Distribution statistics of Total Score across repeated evaluation runs."""
    run_names = sorted(runs, key=_natural_key)
    if not run_names:
        return pd.DataFrame()
    models = [column for column in runs[run_names[0]].columns if column != "Metric"]

    records = []
    for model in models:
        scores = []
        for run_name in run_names:
            df_run = runs[run_name]
            if model not in df_run.columns:
                continue
            scores.append(float(df_run.loc[df_run["Metric"] == "Total Score", model].iloc[0]))
        if not scores:
            continue

        scores = np.asarray(scores)
        record = {
            "Model": model,
            f"{percentile:g}th Percentile Score": round(float(np.percentile(scores, percentile)), 2),
            "Max - Mean": round(float(scores.max() - scores.mean()), 2),
        }
        for threshold in thresholds:
            record[f"Prob > {threshold} (%)"] = round(float(np.mean(scores > threshold) * 100), 2)
        records.append(record)
    return pd.DataFrame(records)
