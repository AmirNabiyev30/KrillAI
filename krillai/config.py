"""Paths, prompts and model identifiers shared across the pipeline."""

from pathlib import Path

MODEL_NAME = "Qwen/Qwen3-1.7B"

# Data ----------------------------------------------------------------
KRILION_DATA_REPO = "https://github.com/Microhx/krillion-answers.git"
KRILION_REPO_DIR = Path("data/krillion-answers")
KRILION_CSV = KRILION_REPO_DIR / "data" / "krillion-answers.csv.gz"

# Artifacts -----------------------------------------------------------
MODELS_DIR = Path("models")
SFT_DIR = MODELS_DIR / "qwen-krillion-sft"
GRPO_DIR = MODELS_DIR / "qwen-krillion-sft-grpo"
BASE_GRPO_DIR = MODELS_DIR / "qwen-krillion-base-grpo"
FILTERED_SFT_DIR = MODELS_DIR / "qwen-krillion-filtered-sft"
FILTERED_SFT_GRPO_DIR = MODELS_DIR / "qwen-krillion-filtered-sft-grpo"

SYSTEM_PROMPT = (
    "You generate valid, uncommon answers to trivia-style questions.\n\n"
    "Return exactly one answer enclosed in <answer> and </answer> tags.\n"
    "Do not include reasoning, explanations, alternatives, or any additional text.\n"
    "Your answer must satisfy all constraints in the question.\n"
    "Do not invent answers."
)
