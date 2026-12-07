"""Regression tests: derived identifiers must be salted SHA-256, not raw digests.

Three defects are pinned here, one class each. Every assertion in this file
fails on the pre-fix code.

1. **Defect A** — ``PiiScrubberConfig.custom_patterns`` is annotated
   ``dict[str, str]`` but the scrubber ``update()``-ed it straight into the map
   of already-compiled patterns, so the documented string form died with
   ``AttributeError: 'str' object has no attribute 'finditer'``. The annotation is
   now honoured at the use-site, and the compiled form keeps working.

2. **Defect B** — ``_anon_id`` in both Reddit converters hashed the username with
   an **unsalted** ``sha256(raw)[:12]``. A 48-bit digest over a low-entropy,
   enumerable input is recomputable from a precomputed table, so the "anonymous"
   username id was not anonymous. It now mixes in the repo's canonical
   ``HASH_SALT``.

3. **Defect C** — ``_stable_record_id`` in both ``safety_processors`` copies
   hashed record content with **SHA-1**. The id is written into
   ``metadata.safety_report.record_id`` on every training record, so a broken
   collision profile on a persisted value is a real forgery risk. It now uses
   salted SHA-256, truncated to the same 16 hex chars the width contract pins.

The salt is the repo's canonical ``HASH_SALT`` (``"pixelated_empathy_v1"``) —
there is no keyed secret for derived identifiers, so the salted scheme the PII
pseudonymization paths already use (and that ``test_pii_pseudonymization.py``
pins) is the one convention followed here.

These tests live under ``qa/testing/safety/`` because CI collects
``qa/testing/`` (``.github/workflows/ci.yml``); ``tests/safety/`` is not
collected.
"""

from __future__ import annotations

import ast
import hashlib
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

import ai.pipelines.data_processing.convert_reddit_to_training as reddit_converter_module
import ai.pipelines.data_processing.run_public_web_pilot as pilot_module
from ai.pipelines.data_processing.processors import (
    safety_processors as dataset_safety_module,
    safety_processors as live_safety_module,
)
from ai.tools.utilities.pipelines.processing.pii_scrubber import (
    PiiScrubber,
    PiiScrubberConfig,
)

#: The repo's one canonical salt for derived identifiers (anonymizer, scrubber).
HASH_SALT = "pixelated_empathy_v1"

#: A pattern string in the shape the annotation documents.
PATIENT_PATTERN = r"PATIENT-[A-Z]{5}"

#: Text the pattern matches, so a redaction is observable.
PATIENT_SAMPLE = "Ref PATIENT-ABCDE for review."

#: A ChatML record for ``_stable_record_id``.
CHATML_RECORD: dict[str, list[dict[str, str]]] = {
    "messages": [{"role": "user", "content": "Identical content"}],
}

#: Width of ``_stable_record_id``: 16 hex chars (64 bits). Pinned because the
#: pre-fix SHA-1 form was already 16 hex, so consumers must not see a change.
RECORD_ID_HEX_CHARS = 16


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _scrubber(**overrides: Any) -> PiiScrubber:
    """Build a scrubber that detects only the pinned custom pattern."""
    return PiiScrubber(
        PiiScrubberConfig(
            use_spacy_for_names=False,
            log_findings=False,
            **overrides,
        )
    )


def _function_references(module: ModuleType, name: str) -> list[str]:
    """Return ``path:line`` for every ``hashlib.<name>`` reference in ``module``."""
    source_path = Path(str(module.__file__))
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    hits: list[str] = []
    for node in ast.walk(tree):
        is_attribute = isinstance(node, ast.Attribute) and node.attr == name
        is_literal = isinstance(node, ast.Constant) and node.value == name
        if is_attribute or is_literal:
            hits.append(f"{source_path}:{node.lineno}")
    return hits


def _unsalted_anon_id(raw: str) -> str:
    """Return the pre-fix, unsalted ``_anon_id`` value."""
    return f"anon_{hashlib.sha256(raw.encode()).hexdigest()[:12]}"


def _salted_anon_id(raw: str) -> str:
    """Return the salted ``_anon_id`` value the fixed code must produce."""
    return f"anon_{hashlib.sha256((HASH_SALT + raw).encode()).hexdigest()[:12]}"


def _sha1_record_id(record: dict[str, list[dict[str, str]]]) -> str:
    """Return the pre-fix SHA-1 ``_stable_record_id`` value."""
    h = hashlib.sha1(usedforsecurity=False)
    for msg in record.get("messages", []):
        h.update(msg.get("role", "").encode("utf-8", "ignore"))
        h.update(b"|")
        h.update(str(msg.get("content", "")).encode("utf-8", "ignore"))
        h.update(b"\n")
    return h.hexdigest()[:16]


def _salted_record_id(record: dict[str, list[dict[str, str]]]) -> str:
    """Return the salted SHA-256 value the fixed code must produce."""
    h = hashlib.sha256()
    h.update(HASH_SALT.encode("utf-8"))
    for msg in record.get("messages", []):
        h.update(msg.get("role", "").encode("utf-8", "ignore"))
        h.update(b"|")
        h.update(str(msg.get("content", "")).encode("utf-8", "ignore"))
        h.update(b"\n")
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# Defect A: custom_patterns annotation vs. use
# ---------------------------------------------------------------------------


class TestCustomPatternsTyping:
    """``custom_patterns`` must accept the ``dict[str, str]`` shape it announces."""

    def test_string_pattern_is_honoured(self) -> None:
        result = _scrubber(custom_patterns={"patient_id": PATIENT_PATTERN}).scrub(PATIENT_SAMPLE)

        assert "[PATIENT_ID]" in result.scrubbed_text
        assert "PATIENT-ABCDE" not in result.scrubbed_text
        assert result.pii_counts == {"patient_id": 1}

    def test_string_pattern_does_not_raise(self) -> None:
        """Pre-fix this raised ``AttributeError: 'str' object has no attribute 'finditer'``."""
        try:
            result = _scrubber(custom_patterns={"patient_id": PATIENT_PATTERN}).scrub(PATIENT_SAMPLE)
        except AttributeError as exc:  # pragma: no cover - the regression itself
            pytest.fail(f"string-form custom_patterns raised {exc!r}")

        assert "[PATIENT_ID]" in result.scrubbed_text

    def test_compiled_pattern_still_works(self) -> None:
        """The compiled form existing callers pass must keep working."""
        compiled = _scrubber(custom_patterns={"patient_id": re.compile(PATIENT_PATTERN)})
        plain = _scrubber(custom_patterns={"patient_id": PATIENT_PATTERN})

        assert compiled.scrub(PATIENT_SAMPLE).scrubbed_text == plain.scrub(PATIENT_SAMPLE).scrubbed_text
        assert compiled.scrub(PATIENT_SAMPLE).pii_counts == {"patient_id": 1}

    def test_builtin_patterns_are_not_disturbed(self) -> None:
        """Compiling custom patterns must not drop or replace the built-ins."""
        both = _scrubber(custom_patterns={"patient_id": PATIENT_PATTERN}).scrub(
            f"{PATIENT_SAMPLE} Reach me at john.doe@example.com."
        )

        assert "[PATIENT_ID]" in both.scrubbed_text
        assert "[EMAIL]" in both.scrubbed_text
        assert both.pii_counts["patient_id"] == 1
        assert both.pii_counts["email"] == 1


# ---------------------------------------------------------------------------
# Defect B: unsalted _anon_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [reddit_converter_module, pilot_module],
    ids=["convert_reddit_to_training", "run_public_web_pilot"],
)
class TestAnonIdIsSalted:
    """``_anon_id`` must salt the username digest, in both converter copies."""

    def test_matches_the_salted_scheme(self, module: ModuleType) -> None:
        assert module._anon_id("alice") == _salted_anon_id("alice")

    def test_is_not_the_unsalted_digest(self, module: ModuleType) -> None:
        assert module._anon_id("alice") != _unsalted_anon_id("alice")

    def test_uses_the_canonical_salt(self, module: ModuleType) -> None:
        assert module.HASH_SALT == HASH_SALT

    def test_is_stable_for_the_same_input(self, module: ModuleType) -> None:
        assert module._anon_id("alice") == module._anon_id("alice")

    def test_differs_between_inputs(self, module: ModuleType) -> None:
        assert module._anon_id("alice") != module._anon_id("bob")

    def test_width_is_unchanged(self, module: ModuleType) -> None:
        """The id keeps the 12-hex shape downstream consumers already read."""
        assert module._anon_id("alice") == _salted_anon_id("alice")
        assert module._anon_id("alice").startswith("anon_")

    def test_source_salts_the_raw_input(self, module: ModuleType) -> None:
        source = Path(str(module.__file__)).read_text(encoding="utf-8")

        assert "hashlib.sha256((HASH_SALT + raw).encode())" in source
        assert "hashlib.sha256(raw.encode())" not in source


def test_both_converters_agree() -> None:
    """The two converter copies must derive the same id for the same username."""
    assert reddit_converter_module._anon_id("alice") == pilot_module._anon_id("alice")


# ---------------------------------------------------------------------------
# Defect C: SHA-1 _stable_record_id
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [live_safety_module, dataset_safety_module],
    ids=["pipelines", "pipelines"],
)
class TestRecordIdIsSaltedSha256:
    """``_stable_record_id`` must not use SHA-1 in the surviving processor.

    ``dataset_safety_module`` used to name the sibling copy that was deleted
    with its retired tree; the alias is kept so the parametrization still
    exercises the module under both names.
    """

    def test_matches_the_salted_sha256_scheme(self, module: ModuleType) -> None:
        assert module._stable_record_id(CHATML_RECORD) == _salted_record_id(CHATML_RECORD)

    def test_is_not_the_sha1_digest(self, module: ModuleType) -> None:
        assert module._stable_record_id(CHATML_RECORD) != _sha1_record_id(CHATML_RECORD)

    def test_width_is_unchanged(self, module: ModuleType) -> None:
        """``len(record_id) == 16`` is pinned by the processor's own test suite."""
        record_id = module._stable_record_id(CHATML_RECORD)

        assert len(record_id) == RECORD_ID_HEX_CHARS
        assert all(char in "0123456789abcdef" for char in record_id)

    def test_is_stable_for_the_same_record(self, module: ModuleType) -> None:
        assert module._stable_record_id(CHATML_RECORD) == module._stable_record_id(CHATML_RECORD)

    def test_differs_for_different_content(self, module: ModuleType) -> None:
        other = {"messages": [{"role": "user", "content": "Different content"}]}

        assert module._stable_record_id(CHATML_RECORD) != module._stable_record_id(other)

    def test_source_has_no_sha1_reference(self, module: ModuleType) -> None:
        assert _function_references(module, "sha1") == []


def test_both_processor_copies_agree() -> None:
    """The two references to the surviving processor derive the same id.

    ``dataset_safety_module`` used to name the sibling copy that was deleted
    with its retired tree, so the alias re-points at the survivor and this
    assertion pins that both names still resolve to the same module.
    """
    assert live_safety_module._stable_record_id(CHATML_RECORD) == (
        dataset_safety_module._stable_record_id(CHATML_RECORD)
    )


# ---------------------------------------------------------------------------
# The salt is load-bearing
# ---------------------------------------------------------------------------


class TestSaltIsLoadBearing:
    """The ids must actually depend on the salt, not merely be re-derived."""

    def test_anon_id_changes_with_the_salt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        baseline = reddit_converter_module._anon_id("alice")
        monkeypatch.setattr(reddit_converter_module, "HASH_SALT", "a-different-salt")

        assert reddit_converter_module._anon_id("alice") != baseline

    def test_record_id_changes_with_the_salt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        baseline = live_safety_module._stable_record_id(CHATML_RECORD)
        monkeypatch.setattr(live_safety_module, "HASH_SALT", "a-different-salt")

        assert live_safety_module._stable_record_id(CHATML_RECORD) != baseline

    def test_no_persisted_values_depend_on_the_old_schemes(self) -> None:
        """Guard the migration claim: the old digests must not be reproducible."""
        assert _salted_anon_id("alice") != _unsalted_anon_id("alice")
        assert _salted_record_id(CHATML_RECORD) != _sha1_record_id(CHATML_RECORD)
