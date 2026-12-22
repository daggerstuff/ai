"""Tests for Qdrant-backed semantic dataset deduplication."""

from __future__ import annotations

import json
from pathlib import Path

from qdrant_client import QdrantClient

from ai.pipelines.semantic_deduplication import (
    JsonlDedupOptions,
    QdrantSemanticDeduplicator,
    SemanticDedupConfig,
    deduplicate_jsonl_file,
    extract_canonical_text,
)


def _topic_embedder(texts: list[str]) -> list[list[float]]:
    """Deterministic 4D embedder mapping semantic topics to unit vectors."""
    vectors: list[list[float]] = []
    for text in texts:
        low = text.lower()
        if "sleep" in low or "insomnia" in low:
            vectors.append([0.99, 0.14, 0.0, 0.0] if "trouble" in low else [0.995, 0.10, 0.0, 0.0])
        elif "grief" in low or "bereavement" in low:
            vectors.append([0.0, 0.0, 1.0, 0.0])
        else:
            vectors.append([0.0, 1.0, 0.0, 0.0])
    return vectors


def test_semantic_dedup_drops_paraphrase_and_resolves_stage_priority() -> None:
    client = QdrantClient(":memory:")
    dedup = QdrantSemanticDeduplicator(
        SemanticDedupConfig(
            collection_name="test_dedup",
            similarity_threshold=0.95,
            embedding_dimension=4,
        ),
        embed_fn=_topic_embedder,
        client=client,
    )

    records = [
        {
            "messages": [{"role": "user", "content": "I have insomnia and cannot rest."}],
            "metadata": {"stage": "stage1_foundation"},
        },
        {
            "messages": [{"role": "user", "content": "I am having trouble with sleep lately."}],
            "metadata": {"stage": "stage1_foundation"},
        },
        {
            "messages": [{"role": "user", "content": "Coping with grief and bereavement."}],
            "metadata": {"stage": "stage2_therapeutic_expertise"},
        },
        {
            "messages": [{"role": "user", "content": "Trouble getting sleep at night."}],
            "metadata": {"stage": "stage4_voice_persona"},
        },
    ]

    kept, stats = dedup.deduplicate_records(records, dataset_name="batch_one", batch_size=2)

    assert stats.total_records == 4
    assert stats.unique_records == 2
    assert stats.semantic_duplicates_removed == 1
    assert stats.stage_conflicts_resolved == 1
    stages = {rec["metadata"]["stage"] for rec in kept}
    assert stages == {"stage2_therapeutic_expertise", "stage4_voice_persona"}


def test_semantic_dedup_persists_across_datasets_and_jsonl(tmp_path: Path) -> None:
    client = QdrantClient(":memory:")
    dedup = QdrantSemanticDeduplicator(
        SemanticDedupConfig(
            collection_name="test_cross_dedup",
            similarity_threshold=0.95,
            embedding_dimension=4,
        ),
        embed_fn=_topic_embedder,
        client=client,
    )

    ds_a = tmp_path / "dataset_a.jsonl"
    ds_b = tmp_path / "dataset_b.jsonl"
    out_a = tmp_path / "out_a.jsonl"
    out_b = tmp_path / "out_b.jsonl"
    report_b = tmp_path / "report_b.json"

    rec_a = {
        "messages": [{"role": "user", "content": "Managing insomnia symptoms."}],
        "metadata": {"stage": "stage2_therapeutic_expertise"},
    }
    ds_a.write_text(json.dumps(rec_a) + "\n", encoding="utf-8")

    ds_b_records = [
        {
            "messages": [{"role": "user", "content": "Managing insomnia symptoms."}],
            "metadata": {"stage": "stage1_foundation"},
        },
        {
            "messages": [{"role": "user", "content": "Managing insomnia symptoms."}],
            "metadata": {"stage": "stage1_foundation"},
        },
        {
            "messages": [{"role": "user", "content": "Having trouble with sleep."}],
            "metadata": {"stage": "stage1_foundation"},
        },
        {
            "messages": [{"role": "user", "content": "Grief support strategies."}],
            "metadata": {"stage": "stage1_foundation"},
        },
    ]
    ds_b.write_text("\n".join(json.dumps(r) for r in ds_b_records) + "\n", encoding="utf-8")

    stats_a = deduplicate_jsonl_file(
        ds_a,
        out_a,
        dedup,
        JsonlDedupOptions(dataset_name="dataset_a"),
    )
    stats_b = deduplicate_jsonl_file(
        ds_b,
        out_b,
        dedup,
        JsonlDedupOptions(
            dataset_name="dataset_b",
            report_path=report_b,
            exact_first=True,
        ),
    )

    assert stats_a.unique_records == 1
    assert stats_b.total_records == 4
    assert stats_b.unique_records == 1
    assert stats_b.semantic_duplicates_removed == 3

    out_records = [json.loads(line) for line in out_b.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(out_records) == 1
    assert "Grief" in extract_canonical_text(out_records[0])

    report = json.loads(report_b.read_text(encoding="utf-8"))
    assert report["semantic_duplicates_removed"] == 3
    assert len(report["duplicate_matches"]) == 2
    assert all(m["matched_dataset"] == "dataset_a" for m in report["duplicate_matches"])
