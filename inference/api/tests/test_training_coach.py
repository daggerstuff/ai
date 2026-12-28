from types import SimpleNamespace

import pytest

from inference.api.training_coach import (
    OutputRejectedError,
    check_adapter,
    decode_reviewed_output,
    runtime_device,
    validate,
)


class TestCoach:
    def test_disabled_and_multiple(self):
        status = SimpleNamespace(
            enabled=True,
            num_adapter_layers=1,
            active_adapters=["v32b"],
            available_adapters=["v32b"],
            merged_adapters=[],
            peft_types={"v32b": "LORA"},
        )
        check_adapter(status)
        status.enabled = False
        with pytest.raises(ValueError, match="coach unavailable"):
            check_adapter(status)
        status.enabled = True
        status.active_adapters = ["v32b", "other"]
        with pytest.raises(ValueError, match="coach unavailable"):
            check_adapter(status)

    def test_citation(self):
        a = {"turn": "t", "skill": "reflect"}
        turns = [{"id": "t", "role": "trainee"}]
        assert validate(a, a, turns) == a
        for bad in (dict(a, turn="unknown"), dict(a, skill="book"), dict(a, text="extra")):
            with pytest.raises(ValueError, match="coach unavailable"):
                validate(bad, bad, turns)


@pytest.mark.parametrize(
    ("terminal", "text", "reason"),
    [
        (0, "", "missing_terminal_eos"),
        (1, "private canary", "reviewed_output_mismatch"),
        (1, '{"turn":"t","skill":"reflect"}', None),
        (1, '{"skill": "reflect", "turn": "t"}', None),
        (1, '{"turn":"t","skill":"reflect","skill":"reflect"}', "reviewed_output_mismatch"),
    ],
)
def test_reviewed_output_diagnostics(terminal, text, reason):
    tokenizer = SimpleNamespace(eos_token_id=1, decode=lambda *_a, **_kw: text)
    tokens = [SimpleNamespace(item=lambda: terminal)]
    expected = {"skill": "reflect", "turn": "t"}
    turns = [{"id": "t", "role": "trainee"}]
    if reason is None:
        assert decode_reviewed_output(tokens, tokenizer, expected, turns) == expected
    else:
        with pytest.raises(OutputRejectedError, match=f"^{reason}$"):
            decode_reviewed_output(tokens, tokenizer, expected, turns)


@pytest.mark.parametrize(
    ("spec", "available", "native", "expected"),
    [
        ({}, False, False, "cpu"),
        ({"device": "cuda:0"}, True, True, "cuda:0"),
        ({"device": "cuda:0"}, False, True, None),
        ({"device": "cuda:0"}, True, False, None),
        ({"device": "cuda:1"}, True, True, None),
    ],
)
def test_runtime_device(spec, available, native, expected):
    def bf16(*, including_emulation):
        assert including_emulation is False
        return native

    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: available, is_bf16_supported=bf16))
    if expected is None:
        with pytest.raises(ValueError, match="coach unavailable"):
            runtime_device(torch, spec)
    else:
        assert runtime_device(torch, spec) == expected
