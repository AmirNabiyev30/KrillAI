"""Dataset loading, prompt-grouped splitting, balanced sampling and formatting."""

from __future__ import annotations

import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from .config import KRILION_CSV, KRILION_DATA_REPO, SYSTEM_PROMPT


def ensure_krillion_data(csv_path: Path = KRILION_CSV) -> Path:
    """Return the path to the krillion-answers CSV, cloning the source repo if needed."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        repo_dir = csv_path.parent.parent
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", KRILION_DATA_REPO, str(repo_dir)], check=True)
    return csv_path


def load_krillion_dataset(csv_path: Path = KRILION_CSV):
    """Load the krillion-answers CSV as a Hugging Face Dataset."""
    from datasets import load_dataset

    return load_dataset("csv", data_files=str(ensure_krillion_data(csv_path)), split="train")


def split_prompt_indices(
    prompts: Sequence[str],
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split row indices into train/validation/test while keeping every prompt in one split."""
    prompts = list(prompts)
    holdout = val_fraction + test_fraction
    splitter = GroupShuffleSplit(n_splits=1, test_size=holdout, random_state=seed)
    train_idx, temp_idx = next(splitter.split(np.arange(len(prompts)), groups=prompts))

    temp_prompts = [prompts[i] for i in temp_idx]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction / holdout,
        random_state=seed,
    )
    val_local, test_local = next(splitter.split(temp_idx, groups=temp_prompts))
    return train_idx, temp_idx[val_local], temp_idx[test_local]


def split_daily_dataset(dataset, val_fraction: float = 0.1, test_fraction: float = 0.1, seed: int = 42):
    """Filter the raw dataset to the daily game mode and split it by prompt."""
    daily = dataset.filter(lambda row: row["mode"] == "daily")
    train_idx, val_idx, test_idx = split_prompt_indices(
        daily["prompt"],
        val_fraction=val_fraction,
        test_fraction=test_fraction,
        seed=seed,
    )
    return daily.select(train_idx), daily.select(val_idx), daily.select(test_idx)


def build_chat_example(example: dict) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    }


def to_chat_dataset(dataset):
    """Add a conversational 'messages' column built from prompt/answer.

    The original columns are kept so the same dataset can still be used to build
    reward lookups and to filter by score.
    """
    return dataset.map(build_chat_example)


def tag_answer(example: dict) -> dict:
    messages = [dict(message) for message in example["messages"]]
    for message in messages:
        if message["role"] == "assistant":
            message["content"] = f"<answer>{message['content']}</answer>"
            break
    return {"messages": messages}


def add_answer_tags(dataset):
    """Wrap assistant answers in <answer>...</answer> tags for SFT."""
    return dataset.map(tag_answer)


def messages_only(dataset):
    """Keep only the 'messages' column, which is what SFTTrainer consumes."""
    return dataset.remove_columns([c for c in dataset.column_names if c != "messages"])


def build_grpo_example(example: dict) -> dict:
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["prompt"]},
        ]
    }


def to_grpo_dataset(dataset):
    """Replace all columns with the chat-style 'prompt' column expected by GRPOTrainer."""
    return dataset.map(build_grpo_example, remove_columns=dataset.column_names)


def extract_user_prompts(messages_column) -> list[str]:
    """Return the user prompt string for every row of a 'messages' column."""
    return [
        next(message["content"] for message in messages if message["role"] == "user")
        for messages in messages_column
    ]


def sample_balanced_indices(prompts: Sequence[str], total_rows: int, seed: int = 42) -> list[int]:
    """Sample row indices evenly across unique prompts.

    Every unique prompt contributes `total_rows // num_unique_prompts` rows. Any
    remaining deficit is filled from the leftover pool, then the result is shuffled.
    """
    prompt_to_indices: dict[str, list[int]] = defaultdict(list)
    for idx, prompt in enumerate(prompts):
        prompt_to_indices[prompt].append(idx)

    num_unique = len(prompt_to_indices)
    base_per_prompt = total_rows // num_unique if num_unique else 0

    rng = np.random.default_rng(seed)
    sampled: list[int] = []
    remaining: list[int] = []

    for indices in prompt_to_indices.values():
        shuffled = list(indices)
        rng.shuffle(shuffled)
        sampled.extend(shuffled[:base_per_prompt])
        remaining.extend(shuffled[base_per_prompt:])

    deficit = total_rows - len(sampled)
    if deficit > 0 and remaining:
        extra = rng.choice(remaining, size=min(deficit, len(remaining)), replace=False)
        sampled.extend(int(idx) for idx in extra)

    rng.shuffle(sampled)
    return sampled[:total_rows]


def sample_balanced_subset(dataset, total_rows: int, prompt_column: str = "prompt", seed: int = 42):
    """Balanced sample of a dataset that stores raw prompts in `prompt_column`."""
    indices = sample_balanced_indices(dataset[prompt_column], total_rows, seed=seed)
    return dataset.select(indices)


def sample_balanced_chat_subset(dataset, total_rows: int, seed: int = 42):
    """Balanced sample of a dataset that stores prompts in a 'messages' column."""
    prompts = extract_user_prompts(dataset["messages"])
    indices = sample_balanced_indices(prompts, total_rows, seed=seed)
    return dataset.select(indices)
