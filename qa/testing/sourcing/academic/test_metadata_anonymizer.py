"""Tests for MetadataExtractor and ContentAnonymizer."""

import ast
import hashlib
import os
import re
import tempfile
from pathlib import Path
from types import ModuleType

import pytest

import ai.pipelines.data_processing.academic.anonymization.anonymizer as anonymizer_module
from ai.pipelines.data_processing.academic.anonymization.anonymizer import ContentAnonymizer
from ai.pipelines.data_processing.academic.metadata_extraction.metadata_extractor import (
    ExtractedMetadata,
    MetadataExtractor,
)

HASH_SALT = "pixelated_empathy_v1"
PSEUDONYM_HEX_LENGTH = 16
EMAIL = "test@example.com"
HASH_TOKEN_PATTERN = re.compile(r"\[HASH:([0-9a-f]+)\]")


def _expected_pseudonym(value: str, salt: str = HASH_SALT) -> str:
    """Return the pseudonym the salted SHA-256 scheme must produce."""
    digest = hashlib.sha256((salt + value).encode()).hexdigest()[:PSEUDONYM_HEX_LENGTH]
    return f"[HASH:{digest}]"


def _hash_token_names(module: ModuleType) -> set[str]:
    """Return the names referenced by the module's ``[HASH:`` f-string."""
    source_path = Path(str(module.__file__))
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.JoinedStr):
            continue
        literals = "".join(str(value.value) for value in node.values if isinstance(value, ast.Constant))
        if "[HASH:" in literals:
            names |= {child.id for child in ast.walk(node) if isinstance(child, ast.Name)}
    return names


class TestMetadataExtractor:
    def test_extract_doi(self) -> None:
        text = "See the paper at DOI: 10.1037/0003-066X.59.1.29 for details."
        result = MetadataExtractor().extract_from_text(text)
        assert result.doi == "10.1037/0003-066X.59.1.29"

    def test_extract_isbn13(self) -> None:
        text = "ISBN: 978-1-59385-982-0"
        result = MetadataExtractor().extract_from_text(text)
        assert result.isbn is not None
        assert result.isbn.startswith("978")

    def test_extract_year(self) -> None:
        text = "Published in 2019 by Academic Press."
        result = MetadataExtractor().extract_from_text(text)
        assert result.publication_year == 2019

    def test_extract_title_and_authors(self) -> None:
        text = "Cognitive Behavioral Therapy Manual\nby Aaron Beck, Judith Beck\nAbstract: This paper..."
        result = MetadataExtractor().extract_from_text(text)
        assert result.title is not None
        assert "Cognitive" in result.title
        assert "Aaron Beck" in result.authors

    def test_extract_keywords(self) -> None:
        text = "Keywords: therapy, CBT, depression, anxiety"
        result = MetadataExtractor().extract_from_text(text)
        assert "therapy" in result.keywords
        assert "CBT" in result.keywords

    def test_extract_abstract(self) -> None:
        text = "Title\n\nAbstract: This study examines CBT effectiveness.\n\nIntroduction: ..."
        result = MetadataExtractor().extract_from_text(text)
        assert result.abstract is not None
        assert "CBT" in result.abstract

    def test_extract_from_file(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("Test Paper\nDOI: 10.1000/test\nKeywords: a, b\n")
            f.flush()
            result = MetadataExtractor().extract(f.name)
            assert result.doi == "10.1000/test"
            assert result.title is not None
            os.unlink(f.name)

    def test_file_not_found(self) -> None:
        with pytest.raises(FileNotFoundError):
            MetadataExtractor().extract("/nonexistent/file.txt")

    def test_to_dict(self) -> None:
        metadata = ExtractedMetadata(title="Test", doi="10.1/test")
        d = metadata.to_dict()
        assert d["title"] == "Test"
        assert d["doi"] == "10.1/test"

    def test_source_format(self) -> None:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("Hello world")
            f.flush()
            result = MetadataExtractor().extract(f.name)
            assert result.source_format == "txt"
            os.unlink(f.name)


class TestContentAnonymizer:
    def test_detect_email(self) -> None:
        anonymizer = ContentAnonymizer()
        text = "Contact John at john.doe@example.com"
        result = anonymizer.anonymize(text)
        assert "john.doe@example.com" not in result.anonymized_text
        assert "REDACTED_EMAIL" in result.anonymized_text
        assert result.total_pii_found >= 1

    def test_detect_phone(self) -> None:
        anonymizer = ContentAnonymizer()
        text = "Call (555) 123-4567 for info"
        result = anonymizer.anonymize(text)
        assert "555" not in result.anonymized_text

    def test_detect_ssn(self) -> None:
        anonymizer = ContentAnonymizer()
        text = "SSN: 123-45-6789"
        result = anonymizer.anonymize(text)
        assert "123-45-6789" not in result.anonymized_text

    def test_hash_mode_emits_salted_sha256(self) -> None:
        anonymizer = ContentAnonymizer()
        result = anonymizer.anonymize(f"Email: {EMAIL}", mode="hash")
        assert EMAIL not in result.anonymized_text
        assert _expected_pseudonym(EMAIL) in result.anonymized_text

    def test_hash_mode_never_emits_an_unsalted_digest(self) -> None:
        anonymizer = ContentAnonymizer()
        result = anonymizer.anonymize(f"Email: {EMAIL}", mode="hash")
        unsalted_sha256 = hashlib.sha256(EMAIL.encode()).hexdigest()
        assert _expected_pseudonym(EMAIL) in result.anonymized_text
        assert f"[HASH:{unsalted_sha256[:PSEUDONYM_HEX_LENGTH]}]" not in result.anonymized_text
        assert f"[HASH:{unsalted_sha256[:8]}]" not in result.anonymized_text

    def test_hash_pseudonym_is_stable_across_runs(self) -> None:
        first = ContentAnonymizer().anonymize(f"Email: {EMAIL}", mode="hash").anonymized_text
        second = ContentAnonymizer().anonymize(f"Email: {EMAIL}", mode="hash").anonymized_text
        assert first == second
        assert first.count("[HASH:") == 1

    def test_hash_pseudonym_depends_on_salt(self, monkeypatch: pytest.MonkeyPatch) -> None:
        baseline = ContentAnonymizer().anonymize(f"Email: {EMAIL}", mode="hash").anonymized_text
        monkeypatch.setattr(anonymizer_module, "HASH_SALT", "a-different-salt")
        other = ContentAnonymizer().anonymize(f"Email: {EMAIL}", mode="hash").anonymized_text
        assert baseline != other
        assert _expected_pseudonym(EMAIL, salt="a-different-salt") in other

    def test_hash_pseudonym_is_64_bits(self) -> None:
        result = ContentAnonymizer().anonymize(f"Email: {EMAIL}", mode="hash")
        token = HASH_TOKEN_PATTERN.search(result.anonymized_text)
        assert token is not None
        assert len(token.group(1)) == PSEUDONYM_HEX_LENGTH

    def test_hash_token_is_salted_in_source(self) -> None:
        assert "HASH_SALT" in _hash_token_names(anonymizer_module)

    def test_pipelines_and_sourcing_copies_stay_byte_identical(self) -> None:
        pipelines_copy = Path(str(anonymizer_module.__file__)).resolve()
        repo_root = pipelines_copy.parents[4]
        sourcing_copy = repo_root / "pipelines/data_processing/academic/anonymization/anonymizer.py"
        assert sourcing_copy.is_file()
        assert pipelines_copy.read_bytes() == sourcing_copy.read_bytes()

    def test_no_pii(self) -> None:
        anonymizer = ContentAnonymizer()
        text = "The quick brown fox jumps over the lazy dog."
        result = anonymizer.anonymize(text)
        assert result.anonymized_text == text
        assert result.total_pii_found == 0

    def test_detect_pii_only(self) -> None:
        anonymizer = ContentAnonymizer()
        text = "Email: a@b.com Phone: 555-123-4567"
        findings = anonymizer.detect_pii(text)
        types = {f["type"] for f in findings}
        assert "email" in types

    def test_has_pii(self) -> None:
        anonymizer = ContentAnonymizer()
        assert anonymizer.has_pii("email: test@test.com")
        assert not anonymizer.has_pii("no PII here")

    def test_custom_patterns(self) -> None:
        anonymizer = ContentAnonymizer(custom_patterns={"patient_id": r"PATIENT-[A-Z]{5}"})
        text = "Record: PATIENT-ABCDE"
        result = anonymizer.anonymize(text)
        assert "PATIENT-ABCDE" not in result.anonymized_text
        assert "REDACTED_PATIENT_ID" in result.anonymized_text

    def test_redactions_track_positions(self) -> None:
        anonymizer = ContentAnonymizer()
        text = "Email: a@b.com"
        result = anonymizer.anonymize(text)
        assert len(result.redactions) >= 1
        assert "position" in result.redactions[0]
        assert result.redactions[0]["type"] == "email"

    def test_to_dict(self) -> None:
        anonymizer = ContentAnonymizer()
        result = anonymizer.anonymize("test@example.com")
        d = result.to_dict()
        assert "anonymized_text" in d
        assert "redactions" in d
        assert "total_pii_found" in d

    def test_digit_only_pseudonym_is_not_rehashed_as_a_card_number(self) -> None:
        value = "user5921@example.com"
        expected = _expected_pseudonym(value)
        assert expected[6:-1].isdigit()
        result = ContentAnonymizer().anonymize(f"Contact {value} or call the office.", mode="hash")
        assert result.anonymized_text == f"Contact {expected} or call the office."
        assert result.total_pii_found == 1
        assert [redaction["type"] for redaction in result.redactions] == ["email"]

    def test_a_pattern_does_not_rewrite_an_earlier_pseudonym(self) -> None:
        anonymizer = ContentAnonymizer(
            custom_patterns={
                "patient_id": r"PATIENT-[A-Z]{5}",
                "pseudonym": r"\[HASH:[0-9a-f]{16}\]",
            }
        )
        result = anonymizer.anonymize("Record: PATIENT-ABCDE", mode="hash")
        assert result.anonymized_text.count("[HASH:") == 1
        assert result.total_pii_found == 1

    def test_containing_match_redacts_the_longer_span(self) -> None:
        anonymizer = ContentAnonymizer()
        result = anonymizer.anonymize("12345@example.com")
        assert result.anonymized_text == "[REDACTED_EMAIL]"
        assert result.total_pii_found == 1

    def test_street_address_wins_over_the_house_number(self) -> None:
        anonymizer = ContentAnonymizer()
        result = anonymizer.anonymize("He lives at 12345 Main St now.")
        assert result.anonymized_text == "He lives at [REDACTED_STREET_ADDRESS] now."

    def test_partially_overlapping_matches_redact_their_union(self) -> None:
        anonymizer = ContentAnonymizer(
            custom_patterns={
                "head": r"abcde",
                "tail": r"cdefg",
            }
        )
        result = anonymizer.anonymize("abcdefg")
        assert result.anonymized_text == "[REDACTED_HEAD]"
        assert result.total_pii_found == 1
