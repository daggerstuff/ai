"""Regression tests: PII pseudonyms must be salted SHA-256, never unsalted MD5.

``redaction_style="hash"`` in the T-tier scrubber
(``tools/utilities/pipelines/processing/pii_scrubber.py``) used to emit
``md5(match)[:8]``. That digest is reversible from a precomputed table, so a
pseudonym it produced over personal data was not a pseudonym at all. The
T-tier copy now emits the same salted SHA-256 pseudonym as the P-tier copy
(``pkg_mera/core/pipelines/processing/pii_scrubber.py``).

Every assertion here fails on the pre-fix code. The tests live under
``qa/testing/safety/`` because CI collects ``qa/testing/``
(``.github/workflows/ci.yml``); ``tests/safety/`` is not collected.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import ai.pkg_mera.core.pipelines.processing.pii_scrubber as p_tier_scrubber_module
import ai.tools.utilities.pipelines.processing.pii_scrubber as tier_scrubber_module
from ai.pipelines.data_processing.processors.safety_processors import (
    HackathonSafetyProcessor,
    SafetyProcessResult,
)
from ai.pkg_mera.core.pipelines.processing.pii_scrubber import (
    PiiScrubber as PiiScrubberP,
    PiiScrubberConfig as PiiScrubberConfigP,
)
from ai.research.gates.pii_redactor import PiiRedactor, PiiRedactorConfig
from ai.tools.utilities.pipelines.processing.pii_scrubber import (
    PiiScrubber,
    PiiScrubberConfig,
)

HASH_SALT = "pixelated_empathy_v1"
EMAIL = "john.doe@example.com"
PHONE = "555-010-9988"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _expected_pseudonym(value: str, salt: str = HASH_SALT) -> str:
    """Return the pseudonym the salted SHA-256 scheme must produce."""
    digest = hashlib.sha256((salt + value).encode()).hexdigest()[:16]
    return f"[HASH:{digest}]"


def _pre_fix_md5_pseudonym(value: str) -> str:
    """Return the reversible pseudonym the pre-fix code emitted."""
    digest = hashlib.md5(value.encode(), usedforsecurity=False).hexdigest()[:8]
    return f"[HASH:{digest}]"


def _hash_config(**overrides: Any) -> PiiScrubberConfig:
    """Build a T-tier config that pseudonymizes instead of tagging."""
    return PiiScrubberConfig(
        redaction_style="hash",
        use_spacy_for_names=False,
        log_findings=False,
        **overrides,
    )


def _chatml(user: str) -> dict[str, Any]:
    """Build the ChatML record shape the dataset pipeline feeds the processor."""
    return {
        "messages": [
            {"role": "system", "content": "You are a clinical assistant."},
            {"role": "user", "content": user},
            {"role": "assistant", "content": "Acknowledged."},
        ],
        "metadata": {"source_family": "mental_health_conversations"},
    }


def _live_processor(**overrides: Any) -> HackathonSafetyProcessor:
    """Build the safety processor the dataset pipeline actually runs."""
    return HackathonSafetyProcessor(pii_config=_hash_config(**overrides))


def _user_content(result: SafetyProcessResult) -> str:
    """Return the scrubbed user message from a processed record."""
    return str(result.cleaned_record["messages"][1]["content"])


def _md5_references(module: ModuleType) -> list[str]:
    """Return ``path:line`` for every md5 reference in ``module``'s AST."""
    source_path = Path(str(module.__file__))
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        is_md5_attribute = isinstance(node, ast.Attribute) and node.attr == "md5"
        is_md5_literal = isinstance(node, ast.Constant) and node.value == "md5"
        if is_md5_attribute or is_md5_literal:
            hits.append(f"{source_path}:{node.lineno}")
    return hits


# ---------------------------------------------------------------------------
# The live paths that import a scrubber
# ---------------------------------------------------------------------------


class TestLiveSafetyProcessorPath:
    """``pipelines/data_processing/processors/safety_processors.py`` path."""

    def test_pseudonymizes_with_salted_sha256(self) -> None:
        result = _live_processor().process(_chatml(f"Reach me at {EMAIL} any time."))

        content = _user_content(result)

        assert _expected_pseudonym(EMAIL) in content
        assert _pre_fix_md5_pseudonym(EMAIL) not in content
        assert result.report.pii_counts.get("email") == 1

    def test_pseudonym_is_stable_across_runs(self) -> None:
        first = _user_content(_live_processor().process(_chatml(f"Reach me at {EMAIL}.")))
        second = _user_content(_live_processor().process(_chatml(f"Reach me at {EMAIL}.")))

        assert first == second
        assert _expected_pseudonym(EMAIL) in first

    def test_never_calls_md5(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The pseudonymization path must not touch ``hashlib.md5`` at all."""

        def _fail(*_args: Any, **_kwargs: Any) -> None:
            raise AssertionError("hashlib.md5 reached in the PII pseudonymization path")

        monkeypatch.setattr(hashlib, "md5", _fail)

        content = _user_content(_live_processor().process(_chatml(f"Reach me at {EMAIL} or {PHONE}.")))

        assert _expected_pseudonym(EMAIL) in content
        assert _expected_pseudonym(PHONE) in content


class TestResearchGatePath:
    """``research/gates/pii_redactor.py`` imports the same T-tier scrubber."""

    def test_pseudonymizes_with_salted_sha256(self) -> None:
        redactor = PiiRedactor(PiiRedactorConfig(redaction_style="hash", use_spacy_for_names=False))

        result = redactor.redact(f"Reach me at {EMAIL}.")

        assert _expected_pseudonym(EMAIL) in result.scrubbed_text
        assert _pre_fix_md5_pseudonym(EMAIL) not in result.scrubbed_text


# ---------------------------------------------------------------------------
# Scheme parity between the two scrubber copies
# ---------------------------------------------------------------------------


class TestSaltedScheme:
    def test_tier_matches_p_tier_output(self) -> None:
        text = f"Reach me at {EMAIL}."
        tier = PiiScrubber(_hash_config()).scrub(text).scrubbed_text
        p_tier = PiiScrubberP(
            PiiScrubberConfigP(redaction_style="hash", use_spacy_for_names=False, log_findings=False)
        ).scrub(text)

        assert tier == p_tier.scrubbed_text
        assert _expected_pseudonym(EMAIL) in tier

    def test_salt_is_part_of_the_pseudonym(self) -> None:
        salted = PiiScrubber(_hash_config()).scrub(EMAIL).scrubbed_text
        other_salt = PiiScrubber(_hash_config(hash_salt="a-different-salt")).scrub(EMAIL).scrubbed_text
        unsalted = f"[HASH:{hashlib.sha256(EMAIL.encode()).hexdigest()[:16]}]"

        assert salted == _expected_pseudonym(EMAIL)
        assert salted != other_salt
        assert salted != unsalted

    @pytest.mark.parametrize("module", [tier_scrubber_module, p_tier_scrubber_module])
    def test_scrubber_source_has_no_md5_reference(self, module: ModuleType) -> None:
        assert _md5_references(module) == []
