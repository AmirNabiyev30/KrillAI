"""Model/tokenizer loading and answer generation."""

from __future__ import annotations

import gc

import torch

from .config import MODEL_NAME, SYSTEM_PROMPT


def load_tokenizer(model_name: str = MODEL_NAME):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(model_name)


def load_base_model(model_name: str = MODEL_NAME, dtype=torch.float16, device: str = "cuda"):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    return model.to(device)


def load_adapter_model(
    adapter_dir,
    model_name: str = MODEL_NAME,
    dtype=torch.float16,
    device: str = "cuda",
    is_trainable: bool = False,
):
    """Load a saved LoRA adapter on top of its own fresh copy of the base model.

    Every call owns its base weights: attaching two adapters to the same base
    model would make PEFT overwrite the shared LoRA layers.
    """
    from peft import PeftModel

    base_model = load_base_model(model_name, dtype=dtype, device=device)
    return PeftModel.from_pretrained(base_model, str(adapter_dir), is_trainable=is_trainable)


def free_vram() -> None:
    """Drop cached GPU memory; delete model references before calling this."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_answer(
    question: str,
    model,
    tokenizer,
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> str:
    """Generate a single answer for `question`. Greedy decoding when temperature == 0."""
    assert isinstance(question, str), "question must be a string"
    assert temperature >= 0, "temperature must be non-negative"

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    ).to(model.device)

    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0}
    if temperature > 0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        outputs = model.generate(**inputs, **gen_kwargs)

    generated_tokens = outputs[0][inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
