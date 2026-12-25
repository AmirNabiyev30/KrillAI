from krillai.evaluation import TIER_LABELS, classify_score, evaluate_model, summarize_scores


def test_classify_score_maps_tiers_and_misses():
    assert classify_score(100) == TIER_LABELS[100]
    assert classify_score(10) == TIER_LABELS[10]
    assert classify_score(45) == "Misc (>0 pts)"
    assert classify_score(0) == "Misses"
    assert classify_score(None) == "Misses"


def test_summarize_scores_totals_and_counts():
    summary = summarize_scores([100, 100, 60, 25, None, 0, -50])

    assert summary["Total Score"] == 285
    assert summary["Krillions (100 pts)"] == 2
    assert summary["Rares (60 pts)"] == 1
    assert summary["Misc (>0 pts)"] == 1
    assert summary["Misses"] == 3
    assert sum(summary[label] for label in summary if label != "Total Score") == 7


def test_evaluate_model_scores_generated_answers():
    lookup = {
        "q1": {"good": 100},
        "q2": {"ok": 30},
    }
    answers = {
        "q1": "<answer>Good</answer>",
        "q2": "<answer>wrong</answer>",
    }

    summary = evaluate_model(answers.__getitem__, lookup)

    assert summary["Total Score"] == 100
    assert summary["Krillions (100 pts)"] == 1
    assert summary["Misses"] == 1
