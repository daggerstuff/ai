"""Regression tests: the T-tier PII scrubber must merge overlapping spans.

``tools/utilities/pipelines/processing/pii_scrubber.py`` resolves overlapping
detections in ``_scrub_text_internal``. Two earlier shapes were wrong in
different directions:

* The original code compared ``end - prev_end`` against ``prev_len``, which is
  not a length comparison at all, so a longer span starting inside a shorter one
  lost and its tail was emitted in clear text::

      earlier candidate   [10, 20)  len 10
      longer candidate    [15, 28)  len 13

      original -> redacts [10, 20) only; chars [20, 28) emitted in clear text

* "Keep the longest span per overlap group" fixed that tail but kept leaking in
  the other direction: retaining ``[15, 28)`` leaves ``[10, 15)`` - characters
  the discarded detection had matched as PII - in clear text.

Overlaps are therefore widened to their union ``[min(start), max(end))``, so
every character any detection claimed is redacted, and the union carries the
label of its longest member. ``TestOverlapUnion`` pins the geometry,
``TestOverlapAccounting`` the merged-count logging, and ``TestTierParity`` the
fact that both copies resolve a partially overlapping pair identically.

Spans are pinned through ``custom_patterns`` so their offsets are exact and
independent of the built-in regex set; the span *values* are synthetic and carry
no meaning beyond their geometry. The tests live under ``qa/testing/safety/``
because CI collects ``qa/testing/`` (``.github/workflows/ci.yml``).
"""

from __future__ import annotations

import logging
import re
from typing import Any

import pytest

import ai.tools.utilities.pipelines.processing.pii_scrubber as tier_scrubber_module
from ai.pkg_mera.core.pipelines.processing.pii_scrubber import (
    PiiScrubber as PiiScrubberP,
    PiiScrubberConfig as PiiScrubberConfigP,
)
from ai.tools.utilities.pipelines.processing.pii_scrubber import (
    PiiScrubber,
    PiiScrubberConfig,
)

#: Filler character for positions no pinned span claims.
SPAN_SEPARATOR = "x"

#: Text the log assertion looks for in the resolver's merge accounting.
MERGED_LOG_MESSAGE = "overlapping match(es) merged"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _config(**overrides: Any) -> PiiScrubberConfig:
    """Build a T-tier config that detects only the pinned custom patterns."""
    settings: dict[str, Any] = {"use_spacy_for_names": False, "log_findings": False}
    settings.update(overrides)
    return PiiScrubberConfig(**settings)


def _pin_spans(spans: list[tuple[str, int, int]]) -> tuple[str, dict[str, re.Pattern[str]]]:
    """Return ``(text, custom_patterns)`` for the given ``(name, start, end)`` spans.

    Every span gets its own letter, so which span owns a given character is
    visible in the scrubbed output. Patterns are passed **compiled**:
    ``custom_patterns`` is annotated ``dict[str, str]`` in both scrubber copies
    but is ``update()``-ed straight into the compiled-pattern map, so a plain
    string raises ``AttributeError: 'str' object has no attribute 'finditer'``.
    That typing mismatch is pre-existing in both copies, tracked separately, and
    deliberately not changed here.
    """
    length = max(end for _, _, end in spans)
    characters = [SPAN_SEPARATOR] * length
    for index, (_, start, end) in enumerate(spans):
        characters[start:end] = [chr(ord("a") + index)] * (end - start)
    text = "".join(characters)
    patterns = {name: re.compile(re.escape(text[start:end])) for name, start, end in spans}
    return text, patterns


class _FakeEntity:
    """Minimal stand-in for a spaCy ``Span`` in ``Doc.ents``."""

    def __init__(self, label: str, text: str, start_char: int, end_char: int, **attributes: Any) -> None:
        self.label_ = label
        self.text = text
        self.start_char = start_char
        self.end_char = end_char
        for name, value in attributes.items():
            setattr(self, name, value)


class _FakeDoc:
    """Minimal stand-in for a spaCy ``Doc``."""

    def __init__(self, entities: list[_FakeEntity]) -> None:
        self.ents = entities


def _scrubber_with_entities(entities: list[_FakeEntity]) -> PiiScrubber:
    """Build a scrubber whose NER stage yields exactly ``entities``."""
    scrubber = PiiScrubber(_config())

    def fake_nlp(_text: str) -> _FakeDoc:
        return _FakeDoc(entities)

    scrubber._nlp = fake_nlp
    return scrubber


# ---------------------------------------------------------------------------
# The leak: partially overlapping spans must be widened to their union
# ---------------------------------------------------------------------------


class TestOverlapUnion:
    """Every character any detection claimed must be redacted."""

    def test_partially_overlapping_pair_redacts_the_union(self) -> None:
        """``[10, 20)`` + ``[15, 28)`` must redact ``[10, 28)`` whole."""
        text, patterns = _pin_spans([("short_span", 10, 20), ("long_span", 15, 28)])

        result = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)

        # Neither detection may leave its own characters in clear text.
        assert text[10:15] not in result.scrubbed_text
        assert text[20:28] not in result.scrubbed_text
        assert result.scrubbed_text.count("[") == 1
        assert "[LONG_SPAN]" in result.scrubbed_text
        assert "[SHORT_SPAN]" not in result.scrubbed_text
        assert result.pii_counts == {"long_span": 1, "short_span": 1}

    def test_union_is_not_truncated_to_the_longer_span(self) -> None:
        """The union keeps the longer span's label but spans both detections."""
        text, patterns = _pin_spans([("long_span", 10, 22), ("short_span", 18, 26)])

        result = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)

        assert text[18:22] not in result.scrubbed_text
        assert text[22:26] not in result.scrubbed_text
        assert result.scrubbed_text.count("[") == 1
        assert "[LONG_SPAN]" in result.scrubbed_text
        assert result.pii_counts == {"long_span": 1, "short_span": 1}

    def test_chained_overlaps_collapse_into_one_redaction(self) -> None:
        """``[10, 20)`` -> ``[15, 28)`` -> ``[25, 40)`` merges into ``[10, 40)``."""
        spans = [("a_span", 10, 20), ("b_span", 15, 28), ("c_span", 25, 40)]
        text, patterns = _pin_spans(spans)

        result = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)

        for name, start, end in spans:
            assert text[start:end] not in result.scrubbed_text, name
        assert result.scrubbed_text.count("[") == 1
        assert result.pii_counts == {"a_span": 1, "b_span": 1, "c_span": 1}

    def test_adjacent_spans_stay_separate(self) -> None:
        """Touching spans do not overlap, so each keeps its own redaction."""
        text, patterns = _pin_spans([("first_span", 10, 20), ("second_span", 20, 30)])

        result = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)

        assert "[FIRST_SPAN]" in result.scrubbed_text
        assert "[SECOND_SPAN]" in result.scrubbed_text
        assert result.pii_counts == {"first_span": 1, "second_span": 1}


# ---------------------------------------------------------------------------
# Discard accounting
# ---------------------------------------------------------------------------


class TestOverlapAccounting:
    """A merged overlap must be counted and logged, not dropped silently."""

    def test_overlapping_span_is_counted_and_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        text, patterns = _pin_spans([("kept_span", 10, 20), ("dropped_span", 15, 25)])
        config = _config(custom_patterns=patterns, log_findings=True)

        with caplog.at_level(logging.INFO, logger=tier_scrubber_module.__name__):
            result = PiiScrubber(config).scrub(text)

        messages = [record.getMessage() for record in caplog.records]
        assert text[10:25] not in result.scrubbed_text
        assert result.scrubbed_text.count("[") == 1
        assert any(MERGED_LOG_MESSAGE in message for message in messages)
        assert any("1 " + MERGED_LOG_MESSAGE in message for message in messages)

    def test_merge_is_not_logged_when_log_findings_disabled(self, caplog: pytest.LogCaptureFixture) -> None:
        text, patterns = _pin_spans([("kept_span", 10, 20), ("dropped_span", 15, 25)])
        config = _config(custom_patterns=patterns, log_findings=False)

        with caplog.at_level(logging.INFO, logger=tier_scrubber_module.__name__):
            PiiScrubber(config).scrub(text)

        assert MERGED_LOG_MESSAGE not in caplog.text


# ---------------------------------------------------------------------------
# spaCy confidence attribute
# ---------------------------------------------------------------------------


class TestSpacyConfidenceAttribute:
    """``Doc.ents`` entities expose ``confidence_`` at most, never ``confidence``."""

    def test_entity_without_confidence_attribute_does_not_raise(self) -> None:
        scrubber = _scrubber_with_entities([_FakeEntity("PERSON", "Alice Smith", 0, 11)])

        matches = scrubber._detect_pii_with_spacy("Alice Smith")

        assert matches == [("name", "Alice Smith", 0, 11)]

    def test_entity_with_low_confidence_is_filtered(self) -> None:
        scrubber = _scrubber_with_entities([_FakeEntity("PERSON", "Alice Smith", 0, 11, confidence_=0.1)])

        assert scrubber._detect_pii_with_spacy("Alice Smith") == []

    def test_entity_with_high_confidence_is_kept(self) -> None:
        scrubber = _scrubber_with_entities([_FakeEntity("PERSON", "Alice Smith", 0, 11, confidence_=0.9)])

        assert scrubber._detect_pii_with_spacy("Alice Smith") == [("name", "Alice Smith", 0, 11)]


# ---------------------------------------------------------------------------
# Scheme parity between the two scrubber copies
# ---------------------------------------------------------------------------


class TestTierParity:
    """T-tier and P-tier must resolve the same overlap the same way."""

    def test_tier_and_p_tier_agree_on_partially_overlapping_input(self) -> None:
        text, patterns = _pin_spans([("short_span", 10, 20), ("long_span", 15, 28)])

        tier = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)
        p_tier = PiiScrubberP(
            PiiScrubberConfigP(use_spacy_for_names=False, log_findings=False, custom_patterns=patterns)
        ).scrub(text)

        assert tier.scrubbed_text == p_tier.scrubbed_text
        assert tier.pii_counts == p_tier.pii_counts
        assert text[10:28] not in tier.scrubbed_text
        assert "[LONG_SPAN]" in tier.scrubbed_text
