"""
Content anonymization module for academic sourcing.

Detects and redacts PII from documents before they enter the training pipeline.
This module wraps the privacy verifier's PII patterns into a standalone service
that can be used by the academic sourcing pipeline.
"""

import hashlib
import logging
import re
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# PII patterns
_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"),
    "phone_us": re.compile(r"\b(?:\+?1[\-\s]?)?\(?\d{3}\)?[\-\s.]?\d{3}[\-\s.]?\d{4}\b"),
    "ssn": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "ip_address": re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    "credit_card": re.compile(r"\b(?:\d[ -]*?){13,16}\b"),
    "date_of_birth": re.compile(r"\b(?:DOB|Date of Birth)[:\s]*\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b", re.IGNORECASE),
    "street_address": re.compile(
        r"\b\d+\s+[A-Za-z]+\s+(?:St|Street|Ave|Avenue|Rd|Road|Dr|Drive|Blvd|Boulevard|Ln|Lane)\b"
    ),
    "zip_code": re.compile(r"\b\d{5}(?:-\d{4})?\b"),
}

# Salt mixed into hash-mode pseudonyms so a precomputed digest table cannot
# reverse them. One canonical salt across every PII pseudonymization path (this
# module and both ``PiiScrubber`` copies) keeps the scheme consistent; changing
# it re-pseudonymizes every hash token produced from that point on.
HASH_SALT = "pixelated_empathy_v1"


def _non_overlapping_spans(
    spans: list[tuple[int, int, str]],
) -> list[tuple[int, int, str]]:
    kept: list[tuple[int, int, str]] = []
    for start, end, pii_type in sorted(spans, key=lambda span: (span[0], -span[1])):
        if kept and start < kept[-1][1]:
            kept_start, kept_end, kept_type = kept[-1]
            if end > kept_end:
                kept[-1] = (kept_start, end, kept_type)
            continue
        kept.append((start, end, pii_type))
    return kept


@dataclass
class AnonymizationResult:
    """Result of content anonymization."""

    anonymized_text: str
    redactions: list[dict[str, str | int]] = field(default_factory=list)
    total_pii_found: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "anonymized_text": self.anonymized_text,
            "redactions": self.redactions,
            "total_pii_found": self.total_pii_found,
        }


class ContentAnonymizer:
    """Detect and redact PII from text content.

    Supports configurable PII patterns and two redaction modes:
    - ``mask`` (default): replace PII with ``[REDACTED_TYPE]``
    - ``hash``: replace PII with a salted SHA-256 pseudonym (stable linkage
      across documents, not reversible from a precomputed digest table)
    """

    def __init__(self, custom_patterns: dict[str, str] | None = None) -> None:
        self._patterns: dict[str, re.Pattern[str]] = dict(_PATTERNS)
        if custom_patterns:
            for name, pattern_str in custom_patterns.items():
                self._patterns[name] = re.compile(pattern_str)

    def anonymize(self, text: str, mode: str = "mask") -> AnonymizationResult:
        """Anonymize text by detecting and redacting PII.

        Args:
            text: Input text to anonymize.
            mode: ``mask`` replaces PII with ``[REDACTED_TYPE]``,
                  ``hash`` replaces with a salted SHA-256 pseudonym.

        Returns:
            AnonymizationResult with redacted text and redaction details.
        """
        spans: list[tuple[int, int, str]] = []

        # Every pattern scans the original text: a pseudonym emitted by one must
        # never be rescanned by the next.
        for pii_type, pattern in self._patterns.items():
            for match in pattern.finditer(text):
                spans.append((match.start(), match.end(), pii_type))

        redacted: list[str] = []
        redactions: list[dict[str, str | int]] = []
        cursor = 0
        for start, end, pii_type in _non_overlapping_spans(spans):
            redacted.append(text[cursor:start])
            redacted.append(self._pseudonym(text[start:end], pii_type, mode))
            redactions.append(
                {
                    "type": pii_type,
                    "position": start,
                    "original_length": end - start,
                }
            )
            cursor = end
        redacted.append(text[cursor:])
        result_text = "".join(redacted)

        return AnonymizationResult(
            anonymized_text=result_text,
            redactions=redactions,
            total_pii_found=len(redactions),
        )

    def _pseudonym(self, value: str, pii_type: str, mode: str) -> str:
        if mode != "hash":
            return f"[REDACTED_{pii_type.upper()}]"
        return f"[HASH:{hashlib.sha256((HASH_SALT + value).encode()).hexdigest()[:16]}]"

    def detect_pii(self, text: str) -> list[dict[str, str | int]]:
        """Detect PII in text without redacting.

        Returns:
            List of dicts with ``type``, ``position``, and ``match`` keys.
        """
        findings: list[dict[str, str | int]] = []
        for pii_type, pattern in self._patterns.items():
            for match in pattern.finditer(text):
                findings.append(
                    {
                        "type": pii_type,
                        "position": match.start(),
                        "match": match.group(0),
                    }
                )
        return findings

    def has_pii(self, text: str) -> bool:
        """Quick check whether any PII pattern matches."""
        return any(pattern.search(text) for pattern in self._patterns.values())
