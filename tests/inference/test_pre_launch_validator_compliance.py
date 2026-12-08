"""Compliance readiness must measure controls this repository actually ships."""

from __future__ import annotations

import pytest

from ai.infrastructure.deployment.pre_launch_validator import PreLaunchValidator, ValidationStatus


@pytest.fixture
def validator(monkeypatch: pytest.MonkeyPatch) -> PreLaunchValidator:
    """A validator that neither opens nor writes its result database."""
    monkeypatch.setattr(PreLaunchValidator, "_init_database", lambda _self: None)
    monkeypatch.setattr(PreLaunchValidator, "_save_result", lambda _self, _result: None)
    return PreLaunchValidator()


def test_compliance_readiness_passes_on_the_shipped_controls(validator: PreLaunchValidator) -> None:
    """The probes must target the shipped compliance controls, not the deleted tree."""
    result = validator.validate_compliance_readiness()

    assert result.status is ValidationStatus.PASSED, result.details
    assert result.details == "Compliance checks: 6/6 passed"
