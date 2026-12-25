"""KrillAI: LoRA SFT + GRPO fine-tuning of Qwen3-1.7B for rare trivia answers.

Submodules are kept import-light so the pure-Python pieces (data sampling,
reward parsing, evaluation aggregation) can be used without a GPU stack.
"""

__version__ = "0.1.0"
