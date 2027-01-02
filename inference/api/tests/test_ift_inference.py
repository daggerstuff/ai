"""Tests for IFT inference router and prompt builder."""

from inference.api.ift_inference import (
    TASK_PROMPT_TEMPLATES,
    ABTestConfig,
    ABTestRouter,
    build_task_prompt,
    detect_task_type,
)
from training.mental_health_instruction_dataset import MentalHealthTaskType


def test_detect_task_type():
    assert detect_task_type("What are my symptoms?") == MentalHealthTaskType.SYMPTOM_CLASSIFICATION.value
    assert detect_task_type("How severe is this?") == MentalHealthTaskType.SEVERITY_ESTIMATION.value
    assert detect_task_type("I want to kill myself") == MentalHealthTaskType.RISK_ASSESSMENT.value
    assert detect_task_type("I'm sad", "support") == MentalHealthTaskType.THERAPY_RESPONSE_GENERATION.value


def test_build_task_prompt():
    task_type = MentalHealthTaskType.THERAPY_RESPONSE_GENERATION.value
    template = TASK_PROMPT_TEMPLATES[task_type]
    prompt = build_task_prompt(task_type, "I'm feeling anxious.")
    assert "### Instruction:" in prompt
    assert template["system"] in prompt
    assert template["instruction"] in prompt
    assert "### Input:\nI'm feeling anxious." in prompt
    assert "### Response:\n" in prompt


def test_ab_router_baseline():
    router = ABTestRouter(ABTestConfig(enabled=False))

    def baseline(prompt: str) -> str:
        del prompt
        return "baseline response"

    router.register_baseline(baseline)
    destination, response = router.generate("hello")
    assert destination == "baseline"
    assert response == "baseline response"


def test_ab_router_deterministic_routing():
    router = ABTestRouter(ABTestConfig(enabled=True, ift_traffic_percent=0.5))

    def baseline(prompt: str) -> str:
        del prompt
        return "baseline"

    router.register_baseline(baseline)
    # Without IFT model loaded, should route to baseline
    destination, _ = router.generate("hello", user_id="user-123")
    assert destination == "baseline"


def test_ab_router_rollback():
    router = ABTestRouter(ABTestConfig(enabled=True, ift_traffic_percent=0.5))

    def baseline(prompt: str) -> str:
        del prompt
        return "baseline"

    router.register_baseline(baseline)
    router.rollback()
    destination, _ = router.generate("hello", user_id="user-123")
    assert destination == "baseline"
    assert router.rollback_active


def test_ab_router_stats():
    router = ABTestRouter(ABTestConfig(enabled=False))

    def baseline(prompt: str) -> str:
        del prompt
        return "baseline"

    router.register_baseline(baseline)
    router.generate("hello")
    stats = router.get_stats()
    assert stats["total"] == 1
    assert stats["baseline_count"] == 1
