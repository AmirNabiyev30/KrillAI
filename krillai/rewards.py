"""Answer parsing and rarity-based rewards for GRPO.

The krillion-answers dataset scores each (prompt, answer) pair by rarity:
100 for a "Krillion", 85 for a "Deep Cut", 60 for a "Rare", 30 for a
"Schooler", 10 for a "Plankton" and other positive scores in between.
Anything the model outputs that is not a known answer for the prompt is a miss.
"""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Mapping, Sequence

MISS_SCORE = -50
REWARD_SCALE = 100.0


def normalize(text) -> str:
    """Case/punctuation-insensitive form used as lookup key."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" .,!?:;\"'")


def extract_question(prompt) -> str:
    """Pull the question text out of a chat-style prompt or a plain string."""
    if isinstance(prompt, list):
        for message in prompt:
            if message.get("role") == "user":
                return message["content"].strip()
    return str(prompt).strip()


def extract_answer(completion) -> str | None:
    """Return the normalized <answer> content, or None if the format is invalid.

    Exactly one non-empty <answer>...</answer> block is required.
    """
    if isinstance(completion, list):
        text = next(
            (message["content"] for message in completion if message.get("role") == "assistant"),
            None,
        )
    else:
        text = completion
    if text is None:
        return None

    matches = re.findall(r"<answer>(.*?)</answer>", str(text), flags=re.DOTALL | re.IGNORECASE)
    if len(matches) != 1 or not matches[0].strip():
        return None
    return normalize(matches[0])


def build_reward_lookup(hf_dataset) -> dict[str, dict[str, int]]:
    """Build {normalized_prompt: {normalized_answer: score}} from a dataset."""
    lookup: dict[str, dict[str, int]] = defaultdict(dict)
    for row in hf_dataset:
        prompt = normalize(row["prompt"])
        answer = normalize(row["answer"])
        score = row["score"]

        existing = lookup[prompt].get(answer)
        if existing is not None and existing != score:
            raise ValueError(
                f"Score collision for prompt {prompt!r} and answer {answer!r}: {existing} vs {score}"
            )
        lookup[prompt][answer] = score
    return dict(lookup)


def score_completion(prompt, completion, lookup: Mapping[str, Mapping[str, int]], miss_score: int = MISS_SCORE) -> int:
    """Look up the rarity score of a completion, falling back to `miss_score`."""
    question = normalize(extract_question(prompt))
    answer = extract_answer(completion)
    if answer is None:
        return miss_score
    return lookup.get(question, {}).get(answer, miss_score)


def grpo_reward_fn(prompts, completions, db, miss_score: int = MISS_SCORE, **kwargs) -> list[float]:
    """Stateless TRL-compatible reward function returning scores scaled to ~[-0.5, 1.0]."""
    return [
        score_completion(prompt, completion, db, miss_score) / REWARD_SCALE
        for prompt, completion in zip(prompts, completions)
    ]


@dataclass
class RewardDiagnostics:
    """Collects per-call reward statistics while GRPO is training."""

    group_size: int = 8
    positive_reward_fraction: list[float] = field(default_factory=list)
    best_reward_per_group: list[float] = field(default_factory=list)
    batch_sizes: list[int] = field(default_factory=list)

    def reset(self) -> None:
        self.positive_reward_fraction.clear()
        self.best_reward_per_group.clear()
        self.batch_sizes.clear()

    def record(self, scores: Sequence[int]) -> None:
        if not scores:
            return
        self.batch_sizes.append(len(scores))
        self.positive_reward_fraction.append(sum(score > 0 for score in scores) / len(scores))

        groups = [scores[i : i + self.group_size] for i in range(0, len(scores), self.group_size)]
        group_bests = [max(group) / REWARD_SCALE for group in groups if group]
        self.best_reward_per_group.append(sum(group_bests) / len(group_bests))

    def to_dataframe(self):
        import pandas as pd

        return pd.DataFrame(
            {
                "positive_reward_fraction": self.positive_reward_fraction,
                "best_reward_per_group": self.best_reward_per_group,
                "batch_size": self.batch_sizes,
            }
        )


def make_reward_fn(
    lookup: Mapping[str, Mapping[str, int]],
    diagnostics: RewardDiagnostics | None = None,
    miss_score: int = MISS_SCORE,
    name: str = "rarity_reward",
):
    """Create a named reward function bound to a lookup table.

    TRL logs each reward function under its name, so `name` should be unique
    per trainer run.
    """

    def reward_fn(prompts, completions, **kwargs) -> list[float]:
        scores = [
            score_completion(prompt, completion, lookup, miss_score)
            for prompt, completion in zip(prompts, completions)
        ]
        if diagnostics is not None:
            diagnostics.record(scores)
        return [score / REWARD_SCALE for score in scores]

    reward_fn.__name__ = name
    return reward_fn


def debug_reward_fn(prompts, completions, db, miss_score: int = MISS_SCORE, samples: int = 3, **kwargs) -> list[float]:
    """Print how the first few prompts/completions parse and score."""
    print("\n=== [DEBUG] reward function diagnostics ===")
    rewards = []
    for i, (prompt, completion) in enumerate(zip(prompts, completions)):
        question = normalize(extract_question(prompt))
        answer = extract_answer(completion)
        score = score_completion(prompt, completion, db, miss_score)
        reward = score / REWARD_SCALE
        rewards.append(reward)

        if i < samples:
            available = list(db.get(question, {}).keys())[:5]
            print(f"  [Sample {i}] question (normalized): {question!r}")
            print(f"  [Sample {i}] raw completion: {completion!r}")
            print(f"  [Sample {i}] extracted answer: {answer!r}")
            print(f"  [Sample {i}] known answers (first 5): {available}")
            print(f"  [Sample {i}] score: {score} | reward: {reward}\n")

    print("=== [DEBUG] end of diagnostics ===\n")
    return rewards
