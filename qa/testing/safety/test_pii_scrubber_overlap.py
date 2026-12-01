"""Regression tests: the T-tier PII scrubber must keep the longest overlapping span.

``tools/utilities/pipelines/processing/pii_scrubber.py`` resolves overlapping
detections in ``_scrub_text_internal``. The pre-fix length test was::

    if filtered_matches and (end - filtered_matches[-1][3]) > (
        filtered_matches[-1][3] - filtered_matches[-1][2]
    ):

That compares *how far the current match extends past the previous match's end*
(``end - prev_end``) against *the previous match's length* (``prev_len``). It
never compares the two span lengths, so it is not the "keep the longer span"
test its comment claims. A longer span that begins inside an earlier, shorter
match therefore loses the comparison, and the part of it past the shorter
match's end is emitted in clear text.

Demonstrated by ``TestLongestSpanWins::test_longer_span_starting_inside_shorter_one_wins``::

    earlier candidate   [10, 20)  len 10
    longer candidate    [15, 28)  len 13

    pre-fix   -> redacts [10, 20) only; chars [20, 28) emitted in clear text
    fixed     -> redacts [15, 28) whole; the longer span wins

The resolver now mirrors the P-tier copy
(``pkg_mera/core/pipelines/processing/pii_scrubber.py``, lines 287-309): keep the
longest span per overlap group and count the discarded ones.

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

#: Text the log assertion looks for in the resolver's discard accounting.
DISCARD_LOG_MESSAGE = "overlapping match(es) discarded"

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
# The leak: a longer overlapping span must not lose to an earlier shorter one
# ---------------------------------------------------------------------------


class TestLongestSpanWins:
    """The retained span must be the longer of an overlapping pair."""

    def test_longer_span_starting_inside_shorter_one_wins(self) -> None:
        """Pre-fix this redacts only ``[10, 20)`` and leaks ``[20, 28)``."""
        text, patterns = _pin_spans([("short_span", 10, 20), ("long_span", 15, 28)])

        result = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)

        leaked_tail = text[20:28]
        assert leaked_tail not in result.scrubbed_text
        assert "[LONG_SPAN]" in result.scrubbed_text
        assert "[SHORT_SPAN]" not in result.scrubbed_text
        assert result.pii_counts == {"long_span": 1}

    def test_earlier_longer_span_is_retained_over_later_shorter(self) -> None:
        """The mirror case: the earlier span is longer and must stay."""
        text, patterns = _pin_spans([("long_span", 10, 22), ("short_span", 18, 26)])

        result = PiiScrubber(_config(custom_patterns=patterns)).scrub(text)

        assert "[LONG_SPAN]" in result.scrubbed_text
        assert "[SHORT_SPAN]" not in result.scrubbed_text
        assert result.pii_counts == {"long_span": 1}


# ---------------------------------------------------------------------------
# Discard accounting
# ---------------------------------------------------------------------------


class TestOverlapAccounting:
    """A discarded overlap must be counted and logged, not dropped silently."""

    def test_shorter_overlapping_span_is_discarded_and_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        text, patterns = _pin_spans([("kept_span", 10, 20), ("dropped_span", 15, 25)])
        config = _config(custom_patterns=patterns, log_findings=True)

        with caplog.at_level(logging.INFO, logger=tier_scrubber_module.__name__):
            result = PiiScrubber(config).scrub(text)

        messages = [record.getMessage() for record in caplog.records]
        assert "[KEPT_SPAN]" in result.scrubbed_text
        assert "[DROPPED_SPAN]" not in result.scrubbed_text
        assert any(DISCARD_LOG_MESSAGE in message for message in messages)
        assert any("1 " + DISCARD_LOG_MESSAGE in message for message in messages)

    def test_discard_is_not_logged_when_log_findings_disabled(self, caplog: pytest.LogCaptureFixture) -> None:
        text, patterns = _pin_spans([("kept_span", 10, 20), ("dropped_span", 15, 25)])
        config = _config(custom_patterns=patterns, log_findings=False)

        with caplog.at_level(logging.INFO, logger=tier_scrubber_module.__name__):
            PiiScrubber(config).scrub(text)

        assert DISCARD_LOG_MESSAGE not in caplog.text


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

    def test_tier_and_p_tier_agree_on_overlapping_input(self) -> None:
        text, patterns = _pin_spans([("short_span", 10, 20), ("long_span", 15, 28)])

        tier = PiiScrubber(_config(custom_patterns=patterns)).scrub(text).scrubbed_text
        p_tier = PiiScrubberP(
            PiiScrubberConfigP(use_spacy_for_names=False, log_findings=False, custom_patterns=patterns)
        ).scrub(text)

        assert tier == p_tier.scrubbed_text
        assert "[LONG_SPAN]" in tier
