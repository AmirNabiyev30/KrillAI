"""Scoring model answers against the krillion rarity lookup tables."""

from __future__ import annotations

from functools import partial
from typing import Callable, Iterable, Mapping

import pandas as pd

from .rewards import extract_answer

TIER_LABELS = {
    100: "Krillions (100 pts)",
    85: "Deep Cuts (85 pts)",
    60: "Rares (60 pts)",
    30: "Schoolers (30 pts)",
    10: "Planktons (10 pts)",
}
MISC_LABEL = "Misc (>0 pts)"
MISS_LABEL = "Misses"
METRIC_LABELS = ["Total Score", *TIER_LABELS.values(), MISC_LABEL, MISS_LABEL]


def classify_score(score: int | None) -> str:
    """Map a lookup score (or None for a miss) to its rarity tier label."""
    if score is None or score <= 0:
        return MISS_LABEL
    return TIER_LABELS.get(score, MISC_LABEL)


def summarize_scores(scores: Iterable[int | None]) -> dict[str, int]:
    """Aggregate scores into the metric row used for evaluation tables."""
    counts = {label: 0 for label in METRIC_LABELS[1:]}
    total = 0
    for score in scores:
        counts[classify_score(score)] += 1
        if score is not None and score > 0:
            total += score
    return {"Total Score": total, **counts}


def evaluate_model(generate_fn: Callable[[str], str], lookup: Mapping[str, Mapping[str, int]]) -> dict[str, int]:
    """Generate an answer for every prompt in `lookup` and tally its rarity tier."""
    scores = []
    for question, answers in lookup.items():
        answer = extract_answer(generate_fn(question))
        scores.append(answers.get(answer) if answer is not None else None)
    return summarize_scores(scores)


def run_evaluation_suite(
    models: dict[str, object],
    lookup: Mapping[str, Mapping[str, int]],
    tokenizer,
    temperature: float = 0.7,
    max_new_tokens: int = 64,
) -> pd.DataFrame:
    """Evaluate every model with a single greedy/sampled generation per test prompt."""
    from .models import generate_answer

    columns = {}
    for model_name, model in models.items():
        print(f"Evaluating {model_name}...")
        generate_fn = partial(
            generate_answer,
            model=model,
            tokenizer=tokenizer,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
        )
        columns[model_name] = evaluate_model(generate_fn, lookup)

    df = pd.DataFrame(columns)
    df.insert(0, "Metric", METRIC_LABELS)
    return df
