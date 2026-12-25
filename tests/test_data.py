import pytest

from krillai.config import SYSTEM_PROMPT
from krillai.data import (
    build_chat_example,
    build_grpo_example,
    extract_user_prompts,
    sample_balanced_indices,
    split_prompt_indices,
    tag_answer,
)


def test_split_prompt_indices_keeps_prompts_in_one_split():
    prompts = [f"prompt {i}" for i in range(20) for _ in range(5)]
    train_idx, val_idx, test_idx = split_prompt_indices(prompts, seed=0)

    splits = [set(train_idx), set(val_idx), set(test_idx)]
    assert not (splits[0] & splits[1]) and not (splits[0] & splits[2]) and not (splits[1] & splits[2])
    assert sum(len(split) for split in splits) == len(prompts)

    prompt_splits = [{prompts[i] for i in split} for split in splits]
    assert not (prompt_splits[0] & prompt_splits[1])
    assert not (prompt_splits[0] & prompt_splits[2])
    assert not (prompt_splits[1] & prompt_splits[2])


def test_sample_balanced_indices_balances_across_prompts():
    prompts = ["common"] * 100 + ["rare"] * 15 + ["medium"] * 40
    indices = sample_balanced_indices(prompts, total_rows=30, seed=7)

    assert len(indices) == 30
    assert len(set(indices)) == 30
    counts = {prompt: sum(prompts[i] == prompt for i in indices) for prompt in set(prompts)}
    assert counts == {"common": 10, "rare": 10, "medium": 10}


def test_sample_balanced_indices_tops_up_when_a_prompt_runs_out():
    prompts = ["common"] * 100 + ["rare"] * 5
    indices = sample_balanced_indices(prompts, total_rows=30, seed=7)

    assert len(indices) == 30
    assert len(set(indices)) == 30
    assert sum(prompts[i] == "rare" for i in indices) == 5


def test_sample_balanced_indices_is_deterministic_and_handles_deficit():
    prompts = ["a"] * 3 + ["b"] * 10
    first = sample_balanced_indices(prompts, total_rows=8, seed=1)
    second = sample_balanced_indices(prompts, total_rows=8, seed=1)

    assert first == second
    assert len(first) == 8
    assert len(set(first)) == 8


def test_sample_balanced_indices_never_exceeds_dataset_size():
    prompts = ["a", "b"]
    assert sorted(sample_balanced_indices(prompts, total_rows=10, seed=0)) == [0, 1]


def test_chat_example_uses_shared_system_prompt():
    example = build_chat_example({"prompt": "Name an animal", "answer": "Kangaroo"})
    messages = example["messages"]
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"] == SYSTEM_PROMPT
    assert messages[1]["content"] == "Name an animal"
    assert messages[2]["content"] == "Kangaroo"


def test_tag_answer_wraps_only_the_assistant_message_without_mutating_input():
    example = build_chat_example({"prompt": "q", "answer": "a"})
    tagged = tag_answer(example)

    assert tagged["messages"][2]["content"] == "<answer>a</answer>"
    assert tagged["messages"][1]["content"] == "q"
    assert example["messages"][2]["content"] == "a"


def test_build_grpo_example_returns_system_and_user_prompt():
    example = build_grpo_example({"prompt": "Name an animal"})
    assert example["prompt"] == [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Name an animal"},
    ]


def test_extract_user_prompts():
    messages = [[{"role": "system", "content": "s"}, {"role": "user", "content": "q1"}], [{"role": "user", "content": "q2"}]]
    assert extract_user_prompts(messages) == ["q1", "q2"]


def test_split_prompt_indices_rejects_invalid_fractions():
    with pytest.raises(ValueError):
        split_prompt_indices(["a", "b", "c"], val_fraction=0.5, test_fraction=0.6)
