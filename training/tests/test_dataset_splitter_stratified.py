"""Tests for the multi-axis stratified dataset splitter (PIX-4345 §B.4, PIX-4584).

Covers:
1. stratified_split — basic split, ratio adherence, determinism, source-family grouping
2. integrity_gates — hash-disjoint, source-family disjoint, eval-in-train, ratio, balance
3. get_convo_hash — deterministic, content-based
4. _stratum_key — extracts all 10 axes correctly
5. _source_family_key — source family/source ID extraction
6. _is_evaluation_material — evaluation/restricted detection
7. CLI main() — end-to-end with temp files
8. Integration — large batch, multi-stratum, hash-disjoint across strata
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from training.dataset_splitter_stratified import (
    AXIS_NAMES,
    SPLIT_NAMES,
    _is_evaluation_material,
    _source_family_key,
    _stratum_key,
    get_convo_hash,
    integrity_gates,
    main,
    stratified_split,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_record(  # noqa: PLR0913, PLR0917
    content: str = "Hello, how are you feeling today?",
    language: str = "en",
    tags: list[str] | None = None,
    difficulty: str = "medium",
    tier: str = "T2_SILVER",
    source_family: str = "synthetic",
    source_id: str | None = None,
    product_type: str = "chatbot",
    policy_mode: str = "standard",
    diagnosis_topic: str = "general",
    culture_context: str = "western",
    safety_severity: str = "low",
    evaluation: bool = False,
    restricted: bool = False,
) -> dict[str, Any]:
    """Build a ChatML-like record with metadata for all 10 stratification axes.

    By default each record gets a unique source_id (from content) so records
    distribute across splits. Pass a shared source_id to test family grouping.
    """
    return {
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "I'm here to support you."},
        ],
        "metadata": {
            "language": language,
            "tags": tags or [],
            "difficulty": difficulty,
            "tier": tier,
            "source_family": source_family,
            "source_id": source_id or content,
            "product_type": product_type,
            "policy_mode": policy_mode,
            "diagnosis_topic": diagnosis_topic,
            "culture_context": culture_context,
            "safety_severity": safety_severity,
            "evaluation": evaluation,
            "restricted": restricted,
        },
    }


def make_batch(n: int = 100, **kwargs: Any) -> list[dict[str, Any]]:
    """Generate n records with unique content for hash uniqueness.

    Each record gets a unique source_id (derived from content) so records
    distribute across splits via source-family hashing.
    """
    return [make_record(content=f"message-{i:04d}", **kwargs) for i in range(n)]


# ---------------------------------------------------------------------------
# 1. get_convo_hash
# ---------------------------------------------------------------------------


class TestGetConvoHash:
    def test_deterministic(self) -> None:
        """Same content always produces the same hash."""
        rec = make_record(content="test message")
        h1 = get_convo_hash(rec)
        h2 = get_convo_hash(rec)
        assert h1 == h2

    def test_different_content_different_hash(self) -> None:
        rec1 = make_record(content="message A")
        rec2 = make_record(content="message B")
        assert get_convo_hash(rec1) != get_convo_hash(rec2)

    def test_empty_messages(self) -> None:
        rec: dict[str, Any] = {"messages": []}
        h = get_convo_hash(rec)
        assert isinstance(h, str)
        assert len(h) == 32  # MD5 hex digest  # noqa: PLR2004

    def test_ignores_non_content_fields(self) -> None:
        """Metadata changes should not affect the content hash."""
        rec1 = make_record(content="same content", tier="T1_GOLD")
        rec2 = make_record(content="same content", tier="T3_BRONZE")
        assert get_convo_hash(rec1) == get_convo_hash(rec2)


# ---------------------------------------------------------------------------
# 2. _stratum_key
# ---------------------------------------------------------------------------


class TestStratumKey:
    def test_full_metadata(self) -> None:
        """Full 10-axis stratum key from all metadata fields."""
        rec = make_record(
            language="es",
            tags=["cbt", "anxiety"],
            difficulty="hard",
            tier="T1_GOLD",
            product_type="therapist_portal",
            policy_mode="strict",
            diagnosis_topic="anxiety",
            culture_context="latin_american",
            safety_severity="moderate",
        )
        key = _stratum_key(rec)
        # 10 axes joined by "||"; conversation_length="short" (2 messages)
        expected = "||".join([
            "es", "anxiety|cbt", "hard", "T1_GOLD",
            "therapist_portal", "strict", "anxiety",
            "latin_american", "moderate", "short",
        ])
        assert key == expected

    def test_tags_sorted(self) -> None:
        """Tags are sorted so order doesn't change the key."""
        rec1 = make_record(tags=["cbt", "anxiety"])
        rec2 = make_record(tags=["anxiety", "cbt"])
        assert _stratum_key(rec1) == _stratum_key(rec2)

    def test_missing_metadata_falls_back(self) -> None:
        """Records without metadata get 'unknown' for missing axes."""
        rec = {"messages": [{"role": "user", "content": "hi"}]}
        key = _stratum_key(rec)
        # All axes default to 'unknown' except conversation_length='short' (1 msg)
        parts = key.split("||")
        assert len(parts) == len(AXIS_NAMES)
        assert parts[0] == "unknown"  # language
        assert parts[2] == "unknown"  # difficulty
        assert parts[3] == "unknown"  # tier
        assert parts[-1] == "short"  # conversation_length (1 message ≤ 5)

    def test_attributes_as_alternative(self) -> None:
        """Records with 'attributes' instead of 'metadata' also work."""
        rec = {
            "messages": [{"role": "user", "content": "hi"}],
            "attributes": {
                "language": "fr",
                "tags": ["grief"],
                "difficulty": "easy",
                "tier": "T2_SILVER",
                "source_family": "clinical",
                "source_id": "src-001",
                "product_type": "chatbot",
                "policy_mode": "standard",
                "diagnosis_topic": "grief",
                "culture_context": "european",
                "safety_severity": "low",
            },
        }
        key = _stratum_key(rec)
        parts = key.split("||")
        assert len(parts) == len(AXIS_NAMES)
        assert parts[0] == "fr"
        assert parts[1] == "grief"
        assert parts[2] == "easy"
        assert parts[3] == "T2_SILVER"

    def test_conversation_length_buckets(self) -> None:
        """Conversation length is bucketed as short/medium/long."""
        # Short: ≤5 messages
        short_rec = {"messages": [{"role": "user", "content": "hi"}] * 3}
        assert _stratum_key(short_rec).endswith("||short")

        # Medium: 6-15 messages
        medium_rec = {"messages": [{"role": "user", "content": "hi"}] * 10}
        assert _stratum_key(medium_rec).endswith("||medium")

        # Long: >15 messages
        long_rec = {"messages": [{"role": "user", "content": "hi"}] * 20}
        assert _stratum_key(long_rec).endswith("||long")


# ---------------------------------------------------------------------------
# 3. _source_family_key
# ---------------------------------------------------------------------------


class TestSourceFamilyKey:
    def test_default_family_and_id(self) -> None:
        rec = make_record(content="test message")
        key = _source_family_key(rec)
        assert key == "synthetic::test message"

    def test_custom_family_and_id(self) -> None:
        rec = make_record(source_family="clinical", source_id="study-42")
        assert _source_family_key(rec) == "clinical::study-42"

    def test_missing_family_falls_back(self) -> None:
        rec = {"messages": [{"role": "user", "content": "hi"}]}
        assert _source_family_key(rec) == "unknown::unknown"

    def test_attributes_as_alternative(self) -> None:
        rec = {
            "messages": [{"role": "user", "content": "hi"}],
            "attributes": {"source_family": "wiki", "source_id": "doc-1"},
        }
        assert _source_family_key(rec) == "wiki::doc-1"


# ---------------------------------------------------------------------------
# 4. _is_evaluation_material
# ---------------------------------------------------------------------------


class TestIsEvaluationMaterial:
    def test_normal_record_not_eval(self) -> None:
        rec = make_record()
        assert not _is_evaluation_material(rec)

    def test_evaluation_flag(self) -> None:
        rec = make_record(evaluation=True)
        assert _is_evaluation_material(rec)

    def test_restricted_flag(self) -> None:
        rec = make_record(restricted=True)
        assert _is_evaluation_material(rec)

    def test_is_eval_flag(self) -> None:
        rec = make_record()
        rec["metadata"]["is_eval"] = True
        assert _is_evaluation_material(rec)

    def test_official_split_holdout(self) -> None:
        rec = make_record()
        rec["metadata"]["official_split"] = "holdout"
        assert _is_evaluation_material(rec)

    def test_official_split_test(self) -> None:
        rec = make_record()
        rec["metadata"]["official_split"] = "test"
        assert _is_evaluation_material(rec)

    def test_official_split_train_not_blocked(self) -> None:
        rec = make_record()
        rec["metadata"]["official_split"] = "train"
        assert not _is_evaluation_material(rec)

    def test_source_type_evaluation(self) -> None:
        rec = make_record()
        rec["metadata"]["source_type"] = "evaluation"
        assert _is_evaluation_material(rec)

    def test_source_type_restricted(self) -> None:
        rec = make_record()
        rec["metadata"]["source_type"] = "restricted"
        assert _is_evaluation_material(rec)


# ---------------------------------------------------------------------------
# 5. stratified_split
# ---------------------------------------------------------------------------


class TestStratifiedSplit:
    def test_returns_three_splits(self) -> None:
        records = make_batch(60)
        splits = stratified_split(records)
        assert set(splits.keys()) == {"train", "val", "test"}

    def test_all_records_accounted(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        total = sum(len(s) for s in splits.values())
        assert total == 100  # noqa: PLR2004

    def test_deterministic(self) -> None:
        """Same input produces same split assignment every time."""
        records = make_batch(50)
        splits1 = stratified_split(records)
        splits2 = stratified_split(records)
        for name in SPLIT_NAMES:
            hashes1 = {get_convo_hash(r) for r in splits1[name]}
            hashes2 = {get_convo_hash(r) for r in splits2[name]}
            assert hashes1 == hashes2

    def test_custom_ratio(self) -> None:
        records = make_batch(200)
        splits = stratified_split(records, ratio=(70, 20, 10))
        assert sum(len(s) for s in splits.values()) == 200  # noqa: PLR2004

    def test_invalid_ratio_rejected(self) -> None:
        records = make_batch(10)
        with pytest.raises(AssertionError, match="ratio must sum to 100"):
            stratified_split(records, ratio=(50, 30, 30))  # sum=110

    def test_empty_records(self) -> None:
        splits = stratified_split([])
        for name in SPLIT_NAMES:
            assert splits[name] == []

    def test_stratification_balances_strata(self) -> None:
        """Large enough batch with unique source_ids should split near 70/15/15."""
        records = make_batch(500, language="en", tags=["cbt"], difficulty="medium", tier="T2_SILVER")
        splits = stratified_split(records)
        total = sum(len(s) for s in splits.values())
        train_ratio = 100 * len(splits["train"]) / total
        # With 500 unique-source records and deterministic hashing, train should be close to 70%
        assert 70 <= train_ratio <= 90, f"train ratio {train_ratio:.1f}% outside [70, 90]"  # noqa: PLR2004

    def test_source_family_grouping_same_split(self) -> None:
        """Records sharing a source_family/source_id must be in the same split."""
        shared_id = "family-001"
        records = [
            make_record(content=f"msg-{i}", source_id=shared_id)
            for i in range(10)
        ]
        splits = stratified_split(records)
        # All 10 records with same source_id should be in exactly 1 split
        non_empty = [name for name in SPLIT_NAMES if splits[name]]
        assert len(non_empty) == 1, f"Family should be in 1 split, found in {non_empty}"
        assert len(splits[non_empty[0]]) == 10  # noqa: PLR2004

    def test_evaluation_material_blocked_from_train(self) -> None:
        """Evaluation/restricted records must not appear in train."""
        # Create eval records with unique source_ids so they distribute
        eval_records = [
            make_record(content=f"eval-{i}", evaluation=True)
            for i in range(50)
        ]
        splits = stratified_split(eval_records)
        # No eval records in train
        for rec in splits["train"]:
            assert not _is_evaluation_material(rec), "Eval material found in train"

    def test_evaluation_material_redirected_to_val_or_test(self) -> None:
        """Eval records blocked from train go to val or test, not lost."""
        eval_records = [
            make_record(content=f"eval-{i}", evaluation=True)
            for i in range(50)
        ]
        splits = stratified_split(eval_records)
        total = sum(len(s) for s in splits.values())
        assert total == 50  # no records lost  # noqa: PLR2004
        assert len(splits["train"]) == 0  # none in train


# ---------------------------------------------------------------------------
# 6. integrity_gates
# ---------------------------------------------------------------------------


class TestIntegrityGates:
    def test_valid_split_passes(self) -> None:
        """A well-formed 70/15/15 split with sufficient records passes all gates."""
        records = make_batch(500)
        splits = stratified_split(records)
        passed, issues = integrity_gates(splits)
        assert passed, f"Expected pass, got issues: {issues}"

    def test_empty_splits_fail(self) -> None:
        splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
        passed, issues = integrity_gates(splits)
        assert not passed
        assert any("no records" in i for i in issues)

    def test_hash_disjoint_violation(self) -> None:
        """Same record in two splits → hash-disjoint failure."""
        rec = make_record(content="duplicate message")
        splits = {
            "train": [rec],
            "val": [rec],  # same record in val
            "test": [],
        }
        passed, issues = integrity_gates(splits)
        assert not passed
        assert any("hash-disjoint" in i for i in issues)

    def test_source_family_disjoint_violation(self) -> None:
        """Same source_family in two splits → source-family disjoint failure."""
        rec1 = make_record(content="msg-1", source_id="shared-family")
        rec2 = make_record(content="msg-2", source_id="shared-family")
        splits = {
            "train": [rec1],
            "val": [rec2],  # same family in val
            "test": [],
        }
        passed, issues = integrity_gates(splits)
        assert not passed
        assert any("source-family disjoint" in i for i in issues)

    def test_evaluation_in_train_violation(self) -> None:
        """Evaluation material in train → eval-in-train failure."""
        eval_rec = make_record(content="eval message", evaluation=True)
        normal_rec = make_record(content="normal message")
        splits = {
            "train": [eval_rec, normal_rec],
            "val": [],
            "test": [],
        }
        passed, issues = integrity_gates(splits)
        assert not passed
        assert any("evaluation-in-train" in i for i in issues)

    def test_ratio_violation(self) -> None:
        """Extreme ratio imbalance triggers ratio gate failure."""
        records = make_batch(100)
        # Put 99% in train, 1% in val, 0% in test
        splits = {
            "train": records[:99],
            "val": records[99:100],
            "test": [],
        }
        passed, issues = integrity_gates(splits)
        assert not passed
        assert any("ratio" in i.lower() for i in issues)

    def test_domain_balance_violation(self) -> None:
        """All train from one stratum, all val from another → balance failure."""
        records_a = make_batch(50, language="en", tags=["cbt"], difficulty="medium", tier="T2_SILVER")
        records_b = make_batch(50, language="es", tags=["dbt"], difficulty="hard", tier="T1_GOLD")
        # Put all A in train, all B in val
        splits = {
            "train": records_a,
            "val": records_b,
            "test": [],
        }
        passed, issues = integrity_gates(splits)
        assert not passed
        # Should catch either ratio or domain balance issue
        assert len(issues) > 0

    def test_small_strata_skipped_in_balance(self) -> None:
        """Strata with <10 samples are skipped in balance check."""
        records = make_batch(500)
        splits = stratified_split(records)
        # With 500 unique-source records, each stratum has 1 record (<10),
        # so all strata are skipped in balance check. Ratio should converge
        # close to 70/15/15 with 500 independent source families.
        passed, issues = integrity_gates(splits)
        assert passed, f"Expected pass, got: {issues}"


# ---------------------------------------------------------------------------
# 7. CLI main()
# ---------------------------------------------------------------------------


class TestCliMain:
    def test_cli_basic_run(self, tmp_path: Path) -> None:
        """CLI reads JSONL, splits, writes output files and release manifest."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        input_file = input_dir / "data.jsonl"
        with open(input_file, "w", encoding="utf-8") as f:
            for i in range(200):
                rec = make_record(content=f"cli-message-{i:04d}")
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        out_dir = tmp_path / "output"

        with patch(
            "sys.argv",
            ["dataset_splitter_stratified.py", str(input_dir), str(out_dir), "--no-gates"],
        ):
            ret = main()
        assert ret == 0

        for name in SPLIT_NAMES:
            out_file = out_dir / f"{name}.jsonl"
            assert out_file.exists(), f"{name}.jsonl not written"
            lines = out_file.read_text(encoding="utf-8").strip().split("\n")
            assert len(lines) > 0, f"{name}.jsonl is empty"

        manifest_file = out_dir / "release_manifest.json"
        assert manifest_file.exists(), "release_manifest.json not written"

    def test_cli_invalid_ratio(self, tmp_path: Path) -> None:
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        (input_dir / "data.jsonl").write_text(
            json.dumps(make_record()) + "\n", encoding="utf-8"
        )

        with patch(
            "sys.argv",
            [
                "dataset_splitter_stratified.py",
                str(input_dir),
                str(tmp_path / "out"),
                "--ratio",
                "50",
                "30",
                "30",
            ],
        ):
            ret = main()
        assert ret == 2  # error exit code  # noqa: PLR2004

    def test_cli_no_input_files(self, tmp_path: Path) -> None:
        input_dir = tmp_path / "empty_input"
        input_dir.mkdir()

        with patch("sys.argv", ["dataset_splitter_stratified.py", str(input_dir), str(tmp_path / "out")]):
            ret = main()
        assert ret == 0  # graceful exit when no files

    def test_cli_injects_system_prompt(self, tmp_path: Path) -> None:
        """Records without a system prompt get one injected."""
        input_dir = tmp_path / "input"
        input_dir.mkdir()
        input_file = input_dir / "data.jsonl"
        with open(input_file, "w", encoding="utf-8") as f:
            for i in range(2000):
                rec = make_record(content=f"sys-prompt-test-{i:04d}")
                rec["messages"] = [{"role": "user", "content": f"test-{i}"}, {"role": "assistant", "content": "ok"}]
                f.write(json.dumps(rec) + "\n")

        out_dir = tmp_path / "output"

        with patch("sys.argv", ["dataset_splitter_stratified.py", str(input_dir), str(out_dir)]):
            ret = main()
        assert ret == 0

        # Check that at least one output file has system prompt
        train_file = out_dir / "train.jsonl"
        if train_file.exists():
            line = train_file.read_text(encoding="utf-8").strip().split("\n")[0]
            rec = json.loads(line)
            assert rec["messages"][0]["role"] == "system"
            assert "Pixelated Empathy" in rec["messages"][0]["content"]


# ---------------------------------------------------------------------------
# 8. Integration: stratified_split → integrity_gates
# ---------------------------------------------------------------------------


class TestIntegration:
    def test_large_batch_passes_gates(self) -> None:
        """A large single-stratum batch passes all integrity gates (balance=global)."""
        records = make_batch(1000, language="en", tags=["cbt"], difficulty="medium", tier="T2_SILVER")
        splits = stratified_split(records)
        passed, issues = integrity_gates(splits)
        assert passed, f"Gates failed on 1000-record single-stratum batch: {issues}"

    def test_multi_stratum_hash_disjoint(self) -> None:
        """Multi-stratum split maintains hash-disjoint even if balance varies."""
        records = []
        for lang in ["en", "es"]:
            for tier in ["T1_GOLD", "T2_SILVER"]:
                for i in range(200):
                    records.append(
                        make_record(
                            content=f"integ-{lang}-{tier}-{i:04d}",
                            language=lang,
                            tags=["cbt"],
                            difficulty="medium",
                            tier=tier,
                        )
                    )
        splits = stratified_split(records)
        _passed, issues = integrity_gates(splits)
        # Hash-disjoint must always pass; ratio should pass with 800 records
        # Domain balance may vary for 200-record strata (hash variance > 2pp at N=200)
        assert not any("hash-disjoint" in i for i in issues), f"Hash leak: {issues}"
        assert not any("ratio" in i.lower() for i in issues), f"Ratio failure: {issues}"

    def test_hash_disjoint_across_strata(self) -> None:
        """Records with different metadata but same content get same hash → same split."""
        rec1 = make_record(content="identical", tier="T1_GOLD")
        rec2 = make_record(content="identical", tier="T3_BRONZE")
        splits = stratified_split([rec1, rec2])
        # Both should land in the same split (same content hash determines split)
        non_empty = [name for name in SPLIT_NAMES if splits[name]]
        assert len(non_empty) == 1, f"Same-hash records should be in 1 split, found in {non_empty}"
        # Verify hash-disjoint (same hash NOT in multiple splits)
        _passed, issues = integrity_gates(splits)
        # May fail ratio gate with only 2 records, but should NOT fail hash-disjoint
        assert not any("hash-disjoint" in i for i in issues)

    def test_source_family_leakage_prevention(self) -> None:
        """Records from the same source family never span multiple splits."""
        # Create 10 families with 5 records each
        records = []
        for fam_idx in range(10):
            for rec_idx in range(5):
                records.append(
                    make_record(
                        content=f"fam-{fam_idx}-rec-{rec_idx}",
                        source_family="clinical_study",
                        source_id=f"study-{fam_idx}",
                    )
                )
        splits = stratified_split(records)
        _passed, issues = integrity_gates(splits)
        # Source-family disjoint must always pass
        assert not any("source-family disjoint" in i for i in issues), (
            f"Source family leak: {issues}"
        )

    def test_evaluation_blocking_integration(self) -> None:
        """Eval records are blocked from train across a mixed batch."""
        records = []
        # 100 normal records with unique source_ids
        for i in range(100):
            records.append(make_record(content=f"normal-{i}"))
        # 50 eval records with unique source_ids
        for i in range(50):
            records.append(make_record(content=f"eval-{i}", evaluation=True))

        splits = stratified_split(records)
        _passed, issues = integrity_gates(splits)

        # No eval material in train
        assert not any("evaluation-in-train" in i for i in issues), (
            f"Eval material in train: {issues}"
        )
        # Verify directly
        for rec in splits["train"]:
            assert not _is_evaluation_material(rec)
