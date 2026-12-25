import pandas as pd

from krillai.analysis import best_runs, grpo_metrics_to_dataframe, score_statistics, summarize_runs
from krillai.evaluation import METRIC_LABELS


def _run_df(base_score, grpo_score, base_misses, grpo_misses):
    return pd.DataFrame(
        {
            "Metric": ["Total Score", "Misses"],
            "Base Model": [base_score, base_misses],
            "SFT + GRPO Model": [grpo_score, grpo_misses],
        }
    )


def _runs():
    return {
        "eval_run_1": _run_df(100, 200, 10, 8),
        "eval_run_2": _run_df(300, 150, 9, 7),
        "eval_run_10": _run_df(200, 250, 8, 9),
    }


def test_summarize_runs_averages_across_runs_in_natural_order():
    summary = summarize_runs(_runs())

    assert summary["Metric"].tolist() == ["Total Score", "Misses"]
    assert summary["Base Model"].tolist() == [200.0, 9.0]
    assert summary["SFT + GRPO Model"].tolist() == [200.0, 8.0]


def test_best_runs_uses_lowest_value_for_misses():
    best = best_runs(_runs())

    total_row = best.loc[best["Metric"] == "Total Score"].iloc[0]
    miss_row = best.loc[best["Metric"] == "Misses"].iloc[0]
    assert total_row["Base Model (Best Run)"] == "eval_run_2 (300)"
    assert total_row["SFT + GRPO Model (Best Run)"] == "eval_run_10 (250)"
    assert miss_row["SFT + GRPO Model (Best Run)"] == "eval_run_2 (7)"
    assert miss_row["Base Model (Best Run)"] == "eval_run_10 (8)"


def test_score_statistics_reports_percentile_and_threshold_rates():
    runs = {
        "run_1": _run_df(2700, 3100, 0, 0),
        "run_2": _run_df(2900, 3200, 0, 0),
    }
    stats = score_statistics(runs, thresholds=(2800, 3000))

    base = stats.loc[stats["Model"] == "Base Model"].iloc[0]
    grpo = stats.loc[stats["Model"] == "SFT + GRPO Model"].iloc[0]

    assert base["Prob > 2800 (%)"] == 50.0
    assert base["Prob > 3000 (%)"] == 0.0
    assert grpo["Prob > 3000 (%)"] == 100.0
    assert grpo["90th Percentile Score"] == 3190.0
    assert grpo["Max - Mean"] == 50.0


def test_grpo_metrics_to_dataframe_extracts_reward_logs():
    log_history = [
        {"loss": 0.1, "step": 10},
        {
            "loss": 0.05,
            "step": 20,
            "reward": 0.4,
            "reward_std": 0.2,
            "frac_reward_zero_std": 0.25,
            "rewards/train_reward/mean": 0.4,
            "rewards/train_reward/std": 0.2,
        },
    ]
    df = grpo_metrics_to_dataframe(log_history)

    assert df["step"].tolist() == [20]
    assert df["mean_reward"].tolist() == [0.4]
    assert df["zero_variance_group_fraction"].tolist() == [0.25]
    assert df["reward_fn_mean"].tolist() == [0.4]
    assert df["reward_fn_std"].tolist() == [0.2]


def test_metric_labels_match_dataframe_rows():
    df = _run_df(1, 2, 3, 4)
    assert df["Metric"].tolist() == [METRIC_LABELS[0], METRIC_LABELS[-1]]
