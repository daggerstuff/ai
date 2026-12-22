from types import SimpleNamespace

import pytest

from inference.api.training_coach import check_adapter, validate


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
