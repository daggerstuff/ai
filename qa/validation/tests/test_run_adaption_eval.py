"""CLI contract of the TherapyBench adaption runner."""

from __future__ import annotations

import pytest

from ai.qa.validation.therapy_bench import run_adaption_eval

EXIT_USAGE_ERROR = 2


def test_cli_requires_an_explicit_questions_file(capsys: pytest.CaptureFixture[str]) -> None:
    """With the shipped golden set gone, a missing --questions must fail fast."""
    with pytest.raises(SystemExit) as excinfo:
        run_adaption_eval.main([])
    assert excinfo.value.code == EXIT_USAGE_ERROR
    assert "--questions" in capsys.readouterr().err
