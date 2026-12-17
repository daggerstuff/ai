from __future__ import annotations

import hashlib

import pytest

from training.build_prompt_disjoint_release import (
    assigned_split,
    normalized_user_prompt,
    verify_pair,
)


def test_user_prompt_normalization_ignores_case_and_whitespace() -> None:
    first = {"messages": [{"role": "user", "content": "Hello\n  THERE"}]}
    second = {"messages": [{"role": "user", "content": " hello there "}]}

    assert normalized_user_prompt(first) == normalized_user_prompt(second)


def test_normalized_prompts_always_receive_the_same_split() -> None:
    first_prompt = {"messages": [{"role": "user", "content": "A  B"}]}
    second_prompt = {"messages": [{"role": "user", "content": "a\nb"}]}
    first_hash = hashlib.sha256(normalized_user_prompt(first_prompt).encode()).hexdigest()
    second_hash = hashlib.sha256(normalized_user_prompt(second_prompt).encode()).hexdigest()

    assert first_hash == second_hash
    assert assigned_split(first_hash) == assigned_split(second_hash)


def test_preserve_system_variant_must_keep_zero_weight_and_identical_other_messages() -> None:
    base = {
        "messages": [
            {"role": "user", "content": "A prompt", "weight": 0},
            {"role": "assistant", "content": "Reply", "weight": 1},
        ]
    }
    preserve = {
        "messages": [
            {"role": "system", "content": "Context", "weight": 0},
            *base["messages"],
        ]
    }

    verify_pair([base], [preserve], "train")

    invalid = {"messages": [{**preserve["messages"][0], "weight": 1}, *base["messages"]]}
    with pytest.raises(ValueError, match="nonzero loss weight"):
        verify_pair([base], [invalid], "train")
