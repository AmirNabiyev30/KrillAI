import pytest

from krillai.rewards import (
    MISS_SCORE,
    RewardDiagnostics,
    build_reward_lookup,
    extract_answer,
    extract_question,
    grpo_reward_fn,
    make_reward_fn,
    normalize,
    score_completion,
)


def test_normalize_strips_case_whitespace_and_punctuation():
    assert normalize("  Hello,   World! ") == "hello, world"


def test_extract_answer_requires_exactly_one_non_empty_tag():
    assert extract_answer("Answer: <answer>Kangaroo</answer>") == "kangaroo"
    assert extract_answer("no tags") is None
    assert extract_answer("<answer></answer>") is None
    assert extract_answer("<answer>cat</answer><answer>dog</answer>") is None


def test_extract_answer_reads_assistant_message_from_chat_list():
    completion = [
        {"role": "assistant", "content": "<answer>Kangaroo</answer>"},
    ]
    assert extract_answer(completion) == "kangaroo"


def test_extract_question_from_chat_prompt():
    prompt = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": " Name an animal. "},
    ]
    assert extract_question(prompt) == "Name an animal."


def test_build_reward_lookup_normalizes_keys_and_rejects_conflicts():
    rows = [
        {"prompt": "Name an animal", "answer": "Kangaroo.", "score": 100},
        {"prompt": "name an animal ", "answer": "koala", "score": 60},
    ]
    lookup = build_reward_lookup(rows)
    assert lookup == {"name an animal": {"kangaroo": 100, "koala": 60}}

    with pytest.raises(ValueError):
        build_reward_lookup(
            [
                {"prompt": "p", "answer": "a", "score": 100},
                {"prompt": "p", "answer": "a", "score": 60},
            ]
        )


def test_score_completion_returns_miss_for_unknown_or_malformed_answers():
    lookup = {"name an animal": {"kangaroo": 100}}
    assert score_completion("Name an animal", "<answer>Kangaroo</answer>", lookup) == 100
    assert score_completion("Name an animal", "<answer>Sloth</answer>", lookup) == MISS_SCORE
    assert score_completion("Name an animal", "no tags", lookup) == MISS_SCORE
    assert score_completion("Unknown prompt", "<answer>Kangaroo</answer>", lookup) == MISS_SCORE


def test_grpo_reward_fn_scales_scores_to_unit_range():
    db = {"q": {"a": 100, "b": 60}}
    rewards = grpo_reward_fn(
        ["q", [{"role": "user", "content": "q"}]],
        ["<answer>a</answer>", "<answer>b</answer>"],
        db,
    )
    assert rewards == [1.0, 0.6]


def test_make_reward_fn_records_diagnostics():
    lookup = {"q": {"good": 100}}
    diagnostics = RewardDiagnostics(group_size=2)
    reward_fn = make_reward_fn(lookup, diagnostics=diagnostics, name="test_reward")

    rewards = reward_fn(
        ["q"] * 4,
        ["<answer>good</answer>", "bad", "bad", "bad"],
    )

    assert reward_fn.__name__ == "test_reward"
    assert rewards == [1.0, MISS_SCORE / 100, MISS_SCORE / 100, MISS_SCORE / 100]
    assert diagnostics.positive_reward_fraction == [0.25]
    assert diagnostics.best_reward_per_group == [0.25]
    assert diagnostics.batch_sizes == [4]
