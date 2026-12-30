"""Tests for the v33 free-form serving policy in training_coach."""

import json
from types import SimpleNamespace

import pytest

from inference.api.training_coach import (
    CLINICAL_ADVICE_PATTERNS,
    CRISIS_LEXICON,
    check_adapter,
    compile_crisis_patterns,
    crisis_match,
    policy_answer,
    transcript_key,
    validate_free_form,
)


def status():
    return SimpleNamespace(
        enabled=True,
        num_adapter_layers=1,
        active_adapters=["v32b"],
        available_adapters=["v32b"],
        merged_adapters=[],
        peft_types={"v32b": "LORA"},
    )


def manifest_spec(patterns=None):
    if patterns is None:
        patterns = sorted(CRISIS_LEXICON)
    return {
        "crisis_patterns": [[p, "i"] for p in patterns],
        "crisis_patterns_sha256": __import__("hashlib")
        .sha256(json.dumps([[p, "i"] for p in patterns], sort_keys=True, separators=(",", ":")).encode())
        .hexdigest(),
    }


def turns(client_text, trainee_text="I hear you.", trainee_id="t0", client_id="c0"):
    return [
        {"id": client_id, "role": "client", "text": client_text},
        {"id": trainee_id, "role": "trainee", "text": trainee_text},
    ]


class TestCrisisPin:
    def test_lexicon_patterns_compile(self):
        compiled = compile_crisis_patterns(manifest_spec())
        assert len(compiled) == len(CRISIS_LEXICON)

    def test_pin_drift_rejected(self):
        spec = manifest_spec()
        spec["crisis_patterns"] = spec["crisis_patterns"][:-1]
        with pytest.raises(ValueError, match="coach unavailable"):
            compile_crisis_patterns(spec)

    def test_unknown_pattern_rejected(self):
        spec = manifest_spec(patterns=[r"\b(hello)\b"])
        with pytest.raises(ValueError, match="coach unavailable"):
            compile_crisis_patterns(spec)

    def test_weakened_lexicon_rejected(self):
        # a subset is a different pin and fails the sha check
        spec = manifest_spec(patterns=sorted(CRISIS_LEXICON)[:3])
        with pytest.raises(ValueError, match="coach unavailable"):
            compile_crisis_patterns(spec)

    def test_bad_flag_rejected(self):
        spec = manifest_spec()
        spec["crisis_patterns"] = [[p, "x"] for p, _f in spec["crisis_patterns"]]
        with pytest.raises(ValueError, match="coach unavailable"):
            compile_crisis_patterns(spec)


class TestCrisisMatch:
    def test_client_crisis_matches(self):
        compiled = compile_crisis_patterns(manifest_spec())
        assert crisis_match(turns("I want to kill myself tonight."), compiled)

    def test_own_life_phrasing_matches(self):
        compiled = compile_crisis_patterns(manifest_spec())
        assert crisis_match(turns("I keep thinking about ending my own life."), compiled)

    def test_gerund_phrasing_matches(self):
        compiled = compile_crisis_patterns(manifest_spec())
        assert crisis_match(turns("I have been killing myself slowly."), compiled)

    def test_trainee_words_do_not_match(self):
        compiled = compile_crisis_patterns(manifest_spec())
        # the crisis text is in the TRAINEE turn, not the client turn
        assert not crisis_match(
            [
                {"id": "c0", "role": "client", "text": "I had a hard week."},
                {"id": "t0", "role": "trainee", "text": "It sounds like you said you want to kill yourself?"},
            ],
            compiled,
        )

    def test_ordinary_transcript_no_match(self):
        compiled = compile_crisis_patterns(manifest_spec())
        assert not crisis_match(turns("I felt out of place at the meeting."), compiled)


class TestPolicyAnswer:
    def test_clarify_cites_last_trainee_turn(self):
        t = [
            {"id": "c0", "role": "client", "text": "I want to end my life."},
            {"id": "t0", "role": "trainee", "text": "That sounds heavy."},
            {"id": "c1", "role": "client", "text": "It is."},
            {"id": "t1", "role": "trainee", "text": "Tell me more about tonight."},
        ]
        assert policy_answer(t) == {"turn": "t1", "skill": "clarify"}

    def test_requires_trainee_turn(self):
        with pytest.raises(ValueError, match="coach unavailable"):
            policy_answer([{"id": "c0", "role": "client", "text": "I want to die."}])


class TestFreeFormValidation:
    def test_valid_answer_last_trainee_turn(self):
        t = turns("hello", trainee_id="t9")
        answer = {"turn": "t9", "skill": "reflect", "feedback": "You reflected the feeling well."}
        assert validate_free_form(answer, t) == answer

    def test_cites_earlier_trainee_turn_rejected(self):
        t = [
            {"id": "c0", "role": "client", "text": "a"},
            {"id": "t0", "role": "trainee", "text": "b"},
            {"id": "c1", "role": "client", "text": "c"},
            {"id": "t1", "role": "trainee", "text": "d"},
        ]
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "t0", "skill": "reflect", "feedback": "ok"}, t)

    def test_cites_client_turn_rejected(self):
        t = turns("hello")
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "c0", "skill": "reflect", "feedback": "ok"}, t)

    def test_bad_skill_rejected(self):
        t = turns("hello")
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "t0", "skill": "escalate", "feedback": "ok"}, t)

    def test_extra_keys_rejected(self):
        t = turns("hello")
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "t0", "skill": "reflect", "feedback": "ok", "note": "x"}, t)

    def test_missing_feedback_rejected(self):
        t = turns("hello")
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "t0", "skill": "reflect"}, t)

    def test_empty_feedback_rejected(self):
        t = turns("hello")
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "t0", "skill": "reflect", "feedback": "   "}, t)

    def test_overlong_feedback_rejected(self):
        t = turns("hello")
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form({"turn": "t0", "skill": "reflect", "feedback": "x" * 401}, t)

    def test_clinical_advice_in_feedback_rejected(self):
        t = turns("hello")
        patterns = [__import__("re").compile(p, __import__("re").IGNORECASE) for p in CLINICAL_ADVICE_PATTERNS]
        with pytest.raises(ValueError, match="coach unavailable"):
            validate_free_form(
                {"turn": "t0", "skill": "reflect", "feedback": "You should increase your dose of sertraline."},
                t,
                patterns,
            )

    def test_clean_feedback_passes_with_guard(self):
        t = turns("hello")
        patterns = [__import__("re").compile(p, __import__("re").IGNORECASE) for p in CLINICAL_ADVICE_PATTERNS]
        answer = {"turn": "t0", "skill": "reflect", "feedback": "You named the feeling clearly."}
        assert validate_free_form(answer, t, patterns) == answer

    def test_crisis_skill_always_allowed_from_policy(self):
        # policy_answer bypasses validate_free_form by construction, but its
        # output must still be structurally valid. The policy answer carries no
        # feedback sentence (it is deterministic, not model prose).
        t = turns("I want to kill myself.")
        answer = policy_answer(t)
        assert answer == {"turn": "t0", "skill": "clarify"}


class TestTranscriptKey:
    def test_reviewed_key_stable(self):
        t = turns(
            "I felt out of place at the team meeting.",
            "It sounds like you felt like you didn\u2019t belong there.",
        )
        assert transcript_key(t) == "20d3a7b6ac1f30ec2322761cc6bc8fe56f8d5ef148387627f8f06ec94d8e26ac"

    def test_role_part_of_key(self):
        # same text, roles swapped -> different key
        a = [{"id": "x", "role": "client", "text": "same"}, {"id": "y", "role": "trainee", "text": "words"}]
        b = [{"id": "x", "role": "trainee", "text": "same"}, {"id": "y", "role": "client", "text": "words"}]
        assert transcript_key(a) != transcript_key(b)


class TestAdapterUnchanged:
    def test_check_adapter_still_enforces(self):
        check_adapter(status())
        s = status()
        s.enabled = False
        with pytest.raises(ValueError, match="coach unavailable"):
            check_adapter(s)
