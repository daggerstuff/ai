"""Tests for the P13 release manifest builder (PIX-4584).

Covers all six P13 evidence categories:
1. distribution — per-split counts, per-stratum counts, per-axis distributions
2. leakage — hash-disjoint, source-family disjoint, eval-in-train
3. provenance — source URLs, licenses, pipeline version
4. pii — redacted/not-redacted counts, PII types
5. hash — content hash lists, file checksums
6. statistics — totals, strata count, axis cardinalities
Plus DVC lineage and human-review approval status.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from training.dataset_splitter_stratified import (
    AXIS_NAMES,
    SPLIT_NAMES,
    stratified_split,
)
from training.release_manifest import (
    DEFAULT_REVIEW_STATUS,
    P13_EVIDENCE_CATEGORIES,
    build_release_manifest,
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
    evaluation: bool = False,
    restricted: bool = False,
    pii_redacted: bool = False,
    pii_types_found: list[str] | None = None,
    source_url: str | None = None,
    license_id: str | None = None,
    source_type: str | None = None,
) -> dict[str, Any]:
    """Build a ChatML record with metadata and optional provenance."""
    meta: dict[str, Any] = {
        "language": language,
        "tags": tags or [],
        "difficulty": difficulty,
        "tier": tier,
        "source_family": source_family,
        "source_id": source_id or content,
        "evaluation": evaluation,
        "restricted": restricted,
        "pii_redacted": pii_redacted,
    }
    if pii_types_found:
        meta["pii_types_found"] = pii_types_found

    record: dict[str, Any] = {
        "messages": [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "I'm here to support you."},
        ],
        "metadata": meta,
    }

    # Attach provenance if any provenance field is set
    provenance: dict[str, str] = {}
    if source_url:
        provenance["source_url"] = source_url
    if license_id:
        provenance["license"] = license_id
    if source_type:
        provenance["source_type"] = source_type
    if provenance:
        record["provenance"] = provenance

    return record


def make_batch(n: int = 100, **kwargs: Any) -> list[dict[str, Any]]:
    return [make_record(content=f"message-{i:04d}", **kwargs) for i in range(n)]


# ---------------------------------------------------------------------------
# 1. build_release_manifest — structure
# ---------------------------------------------------------------------------


class TestBuildReleaseManifestStructure:
    def test_returns_dict_with_required_keys(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert isinstance(manifest, dict)

        required_top_keys = {
            "release_version",
            "pipeline_version",
            "created_at",
            "split_ratio",
            "gates_passed",
            "p13_evidence_categories",
            "distribution",
            "leakage",
            "provenance",
            "pii",
            "hash",
            "statistics",
            "dvc_lineage",
            "human_review",
        }
        assert required_top_keys <= set(manifest.keys())

    def test_p13_evidence_categories_present(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["p13_evidence_categories"] == list(P13_EVIDENCE_CATEGORIES)
        assert set(P13_EVIDENCE_CATEGORIES) == {
            "distribution",
            "leakage",
            "provenance",
            "pii",
            "hash",
            "statistics",
        }

    def test_split_ratio_recorded(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(70, 20, 10))
        assert manifest["split_ratio"] == [70, 20, 10]

    def test_gates_passed_recorded(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10), gates_passed=True)
        assert manifest["gates_passed"] is True

    def test_gates_failed_recorded(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10), gates_passed=False)
        assert manifest["gates_passed"] is False

    def test_pipeline_version(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["pipeline_version"] == "modern-dataset-provenance-v1"

    def test_release_version_defaults_none(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["release_version"] is None

    def test_json_serializable(self) -> None:
        """Manifest must be JSON-serializable for writing to disk."""
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        serialized = json.dumps(manifest, ensure_ascii=False, indent=2)
        assert isinstance(serialized, str)
        deserialized = json.loads(serialized)
        assert deserialized["distribution"]["total_records"] == 50  # noqa: PLR2004


# ---------------------------------------------------------------------------
# 2. distribution evidence
# ---------------------------------------------------------------------------


class TestDistributionEvidence:
    def test_total_records(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["distribution"]["total_records"] == 100  # noqa: PLR2004

    def test_per_split_counts(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        per_split = manifest["distribution"]["per_split"]
        assert set(per_split.keys()) == set(SPLIT_NAMES)
        total = sum(per_split.values())
        assert total == 100  # noqa: PLR2004

    def test_per_stratum_counts(self) -> None:
        records = make_batch(50, language="en", tags=["cbt"]) + make_batch(50, language="es", tags=["dbt"])
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        per_stratum = manifest["distribution"]["per_stratum"]
        assert isinstance(per_stratum, dict)
        # Should have entries for each stratum
        assert len(per_stratum) >= 1

    def test_per_axis_distributions(self) -> None:
        records = make_batch(50, language="en") + make_batch(50, language="es")
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        per_axis = manifest["distribution"]["per_axis"]
        # Should have entries for all AXIS_NAMES
        assert set(per_axis.keys()) == set(AXIS_NAMES)
        # Language axis should have both "en" and "es" values
        lang_dist = per_axis["language"]
        assert isinstance(lang_dist, dict)
        for split_name in SPLIT_NAMES:
            assert split_name in lang_dist


# ---------------------------------------------------------------------------
# 3. leakage evidence
# ---------------------------------------------------------------------------


class TestLeakageEvidence:
    def test_hash_disjoint_passes(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        leakage = manifest["leakage"]
        assert leakage["hash_disjoint"]["passed"] is True
        assert leakage["hash_disjoint"]["leaked_count"] == 0

    def test_hash_disjoint_fails(self) -> None:
        rec = make_record(content="duplicate")
        splits = {"train": [rec], "val": [rec], "test": []}
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        leakage = manifest["leakage"]
        assert leakage["hash_disjoint"]["passed"] is False
        assert leakage["hash_disjoint"]["leaked_count"] > 0

    def test_source_family_disjoint_passes(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        leakage = manifest["leakage"]
        assert leakage["source_family_disjoint"]["passed"] is True

    def test_source_family_disjoint_fails(self) -> None:
        rec1 = make_record(content="msg-1", source_id="shared")
        rec2 = make_record(content="msg-2", source_id="shared")
        splits = {"train": [rec1], "val": [rec2], "test": []}
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        leakage = manifest["leakage"]
        assert leakage["source_family_disjoint"]["passed"] is False
        assert leakage["source_family_disjoint"]["leaked_count"] > 0

    def test_evaluation_in_train_passes(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        leakage = manifest["leakage"]
        assert leakage["evaluation_in_train"]["passed"] is True
        assert leakage["evaluation_in_train"]["blocked_count"] == 0

    def test_evaluation_in_train_fails(self) -> None:
        eval_rec = make_record(content="eval-msg", evaluation=True)
        normal_rec = make_record(content="normal-msg")
        splits = {"train": [eval_rec, normal_rec], "val": [], "test": []}
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        leakage = manifest["leakage"]
        assert leakage["evaluation_in_train"]["passed"] is False
        assert leakage["evaluation_in_train"]["blocked_count"] > 0


# ---------------------------------------------------------------------------
# 4. provenance evidence
# ---------------------------------------------------------------------------


class TestProvenanceEvidence:
    def test_empty_provenance(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        provenance = manifest["provenance"]
        assert provenance["source_urls"] == []
        assert provenance["licenses"] == []
        assert provenance["pipeline_version"] == "modern-dataset-provenance-v1"

    def test_with_provenance(self) -> None:
        records = [
            make_record(
                content=f"msg-{i}",
                source_url=f"https://example.com/source-{i % 3}",
                license_id="CC-BY-4.0",
                source_type="web_scrape",
            )
            for i in range(50)
        ]
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        provenance = manifest["provenance"]
        # 3 unique URLs (i % 3)
        assert len(provenance["source_urls"]) == 3  # noqa: PLR2004
        assert "CC-BY-4.0" in provenance["licenses"]
        assert "web_scrape" in provenance["source_types"]

    def test_provenance_from_metadata(self) -> None:
        records = make_batch(50)
        for rec in records:
            rec["metadata"]["source_url"] = "https://example.com/data"
            rec["metadata"]["license"] = "MIT"
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        provenance = manifest["provenance"]
        assert "https://example.com/data" in provenance["source_urls"]
        assert "MIT" in provenance["licenses"]


# ---------------------------------------------------------------------------
# 5. PII evidence
# ---------------------------------------------------------------------------


class TestPiiEvidence:
    def test_no_pii(self) -> None:
        records = make_batch(50, pii_redacted=False)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        pii = manifest["pii"]
        assert pii["redacted_records"] == 0
        assert pii["not_redacted_records"] == 50  # noqa: PLR2004
        assert pii["pii_types_found"] == []
        assert pii["gate_name"] == "gate0_pii_redaction"

    def test_all_redacted(self) -> None:
        records = make_batch(50, pii_redacted=True, pii_types_found=["email", "phone"])
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        pii = manifest["pii"]
        assert pii["redacted_records"] == 50  # noqa: PLR2004
        assert pii["not_redacted_records"] == 0
        assert "email" in pii["pii_types_found"]
        assert "phone" in pii["pii_types_found"]

    def test_mixed_redaction(self) -> None:
        records = make_batch(25, pii_redacted=True, pii_types_found=["email"]) + make_batch(25, pii_redacted=False)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        pii = manifest["pii"]
        assert pii["redacted_records"] == 25  # noqa: PLR2004
        assert pii["not_redacted_records"] == 25  # noqa: PLR2004
        assert "email" in pii["pii_types_found"]


# ---------------------------------------------------------------------------
# 6. hash evidence
# ---------------------------------------------------------------------------


class TestHashEvidence:
    def test_content_hashes_present(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        hashes = manifest["hash"]
        assert "content_hashes" in hashes
        for name in SPLIT_NAMES:
            assert name in hashes["content_hashes"]
            assert isinstance(hashes["content_hashes"][name], list)

    def test_hash_algorithm(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["hash"]["hash_algorithm"] == "md5"

    def test_file_checksums_without_dir(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10), out_dir=None)
        assert manifest["hash"]["file_checksums"] == {}

    def test_file_checksums_with_dir(self, tmp_path: Path) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        # Write split files to tmp_path
        for name, items in splits.items():
            with open(tmp_path / f"{name}.jsonl", "w") as f:
                for item in items:
                    f.write(json.dumps(item) + "\n")
        manifest = build_release_manifest(splits, ratio=(80, 10, 10), out_dir=tmp_path)
        checksums = manifest["hash"]["file_checksums"]
        for name in SPLIT_NAMES:
            if splits[name]:  # only check non-empty splits
                assert name in checksums
                assert len(checksums[name]) == 32  # MD5 hex  # noqa: PLR2004


# ---------------------------------------------------------------------------
# 7. statistics evidence
# ---------------------------------------------------------------------------


class TestStatisticsEvidence:
    def test_total_records(self) -> None:
        records = make_batch(100)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["statistics"]["total_records"] == 100  # noqa: PLR2004

    def test_total_strata(self) -> None:
        records = make_batch(50, language="en", tags=["cbt"]) + make_batch(50, language="es", tags=["dbt"])
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["statistics"]["total_strata"] >= 1

    def test_axis_cardinalities(self) -> None:
        records = make_batch(50, language="en") + make_batch(50, language="es")
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        cardinalities = manifest["statistics"]["axis_cardinalities"]
        assert set(cardinalities.keys()) == set(AXIS_NAMES)
        # Language has 2 unique values
        assert cardinalities["language"] == 2  # noqa: PLR2004

    def test_axis_unique_values(self) -> None:
        records = make_batch(50, language="en") + make_batch(50, language="es")
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        unique_values = manifest["statistics"]["axis_unique_values"]
        assert "en" in unique_values["language"]
        assert "es" in unique_values["language"]

    def test_conversation_length_distribution(self) -> None:
        records = make_batch(50)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        conv_dist = manifest["statistics"]["conversation_length_distribution"]
        # All records have 2 messages → "short"
        assert "short" in conv_dist


# ---------------------------------------------------------------------------
# 8. DVC lineage
# ---------------------------------------------------------------------------


class TestDvcLineage:
    def test_dvc_lineage_present(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        dvc = manifest["dvc_lineage"]
        assert "available_versions" in dvc
        assert "tracked" in dvc
        assert isinstance(dvc["available_versions"], list)

    def test_dvc_lineage_graceful_failure(self) -> None:
        """DVC lineage section is present even if data_versioning fails."""
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        # Even if no git repo or versions, structure should be present
        assert "dvc_lineage" in manifest


# ---------------------------------------------------------------------------
# 9. human-review approval
# ---------------------------------------------------------------------------


class TestHumanReview:
    def test_default_status_pending(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        review = manifest["human_review"]
        assert review["status"] == DEFAULT_REVIEW_STATUS
        assert review["approved_by"] is None
        assert review["approved_at"] is None
        assert review["notes"] is None

    def test_status_is_pending(self) -> None:
        records = make_batch(10)
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10))
        assert manifest["human_review"]["status"] == "pending"


# ---------------------------------------------------------------------------
# 10. Integration
# ---------------------------------------------------------------------------


class TestReleaseManifestIntegration:
    def test_full_pipeline_manifest(self) -> None:
        """End-to-end: split → build manifest → all categories present."""
        records = make_batch(
            100,
            language="en",
            tags=["cbt"],
            difficulty="medium",
            tier="T2_SILVER",
            pii_redacted=True,
            pii_types_found=["email"],
            source_url="https://example.com/cbt",
            license_id="CC-BY-4.0",
            source_type="curated",
        ) + make_batch(
            100,
            language="es",
            tags=["dbt"],
            difficulty="hard",
            tier="T1_GOLD",
            pii_redacted=True,
            pii_types_found=["phone"],
            source_url="https://example.com/dbt",
            license_id="MIT",
            source_type="curated",
        )
        splits = stratified_split(records)
        manifest = build_release_manifest(splits, ratio=(80, 10, 10), gates_passed=True)

        # All P13 categories present
        for cat in P13_EVIDENCE_CATEGORIES:
            assert cat in manifest, f"Missing P13 category: {cat}"

        # Distribution
        assert manifest["distribution"]["total_records"] == 200  # noqa: PLR2004

        # Leakage — should all pass since stratified_split handles grouping
        assert manifest["leakage"]["hash_disjoint"]["passed"] is True
        assert manifest["leakage"]["source_family_disjoint"]["passed"] is True
        assert manifest["leakage"]["evaluation_in_train"]["passed"] is True

        # Provenance
        assert len(manifest["provenance"]["source_urls"]) == 2  # noqa: PLR2004
        assert "CC-BY-4.0" in manifest["provenance"]["licenses"]
        assert "MIT" in manifest["provenance"]["licenses"]

        # PII
        assert manifest["pii"]["redacted_records"] == 200  # noqa: PLR2004
        assert "email" in manifest["pii"]["pii_types_found"]
        assert "phone" in manifest["pii"]["pii_types_found"]

        # Hash
        assert manifest["hash"]["hash_algorithm"] == "md5"

        # Statistics
        assert manifest["statistics"]["total_records"] == 200  # noqa: PLR2004
        assert manifest["statistics"]["axis_cardinalities"]["language"] == 2  # noqa: PLR2004

        # DVC lineage
        assert "available_versions" in manifest["dvc_lineage"]

        # Human review
        assert manifest["human_review"]["status"] == "pending"

    def test_manifest_with_eval_records(self) -> None:
        """Manifest correctly reports eval-in-train when eval records leak."""
        eval_rec = make_record(content="eval-msg", evaluation=True)
        normal_rec = make_record(content="normal-msg")
        splits = {"train": [eval_rec, normal_rec], "val": [], "test": []}
        manifest = build_release_manifest(splits, ratio=(100, 0, 0), gates_passed=False)
        assert manifest["leakage"]["evaluation_in_train"]["passed"] is False
        assert manifest["gates_passed"] is False
