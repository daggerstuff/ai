#!/usr/bin/env python3
"""Qdrant-backed semantic dataset deduplication with stage-priority resolution.

Complements exact-hash deduplication in ``ingestion_deduplication.py`` by
detecting near-duplicate training records across datasets using dense vector
similarity in Qdrant while preserving higher-priority training stages.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

from ai.pipelines.ingestion_deduplication import (
    compute_primary_hash,
    deduplicate_records as exact_deduplicate_records,
    get_stage_priority,
)

logger = logging.getLogger(__name__)

DEFAULT_DEDUP_COLLECTION = "pixelated_dataset_dedup"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_SIMILARITY_THRESHOLD = 0.92
_DEDUP_NAMESPACE = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")

EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass(frozen=True)
class SemanticDuplicateMatch:
    """Details recorded when an incoming record matches an existing vector."""

    incoming_hash: str
    matched_point_id: str
    matched_dataset: str
    similarity_score: float
    action: str  # "dropped" | "replaced_lower_stage"


@dataclass
class SemanticDedupStats:
    """Summary metrics from a semantic deduplication run."""

    total_records: int = 0
    unique_records: int = 0
    semantic_duplicates_removed: int = 0
    stage_conflicts_resolved: int = 0
    records_by_stage: dict[str, int] = field(default_factory=dict)
    duplicate_matches: list[SemanticDuplicateMatch] = field(default_factory=list)


def extract_canonical_text(record: dict[str, Any]) -> str:
    """Extract normalized text from a training record for embedding."""
    messages = record.get("messages")
    if isinstance(messages, list) and messages:
        parts = []
        for msg in messages:
            if isinstance(msg, dict):
                role = str(msg.get("role", "")).strip()
                content = str(msg.get("content", "")).strip()
                if content:
                    parts.append(f"{role}: {content}" if role else content)
        if parts:
            return "\n".join(parts)

    prompt = str(record.get("prompt", "")).strip()
    response = str(record.get("response", "")).strip()
    if prompt or response:
        return f"user: {prompt}\nassistant: {response}".strip()

    for key in ("text", "content", "input"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()

    return json.dumps(record, sort_keys=True, ensure_ascii=False)


def deterministic_record_point_id(content_hash: str) -> str:
    """Map a record content hash to a deterministic UUID for Qdrant."""
    return str(uuid.uuid5(_DEDUP_NAMESPACE, f"dataset-dedup:{content_hash}"))


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=False))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _normalize_vector(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


def build_sentence_transformer_embedder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> tuple[EmbedFn, int]:
    """Create a batch embedding callable using SentenceTransformer."""
    if SentenceTransformer is None:
        raise RuntimeError("sentence-transformers is required when no custom embed_fn is supplied")
    model = SentenceTransformer(model_name, device="cpu")
    dim = model.get_embedding_dimension()
    if dim is None:
        dim = 384

    def _embed(texts: list[str]) -> list[list[float]]:
        vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [
            [float(v) for v in row.tolist()] if hasattr(row, "tolist") else [float(v) for v in row] for row in vectors
        ]

    return _embed, int(dim)


@dataclass(frozen=True)
class SemanticDedupConfig:
    """Configuration for QdrantSemanticDeduplicator."""

    collection_name: str = DEFAULT_DEDUP_COLLECTION
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    embedding_dimension: int = 384
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None
    embedding_model: str = DEFAULT_EMBEDDING_MODEL


class QdrantSemanticDeduplicator:
    """Cross-dataset semantic deduplicator backed by a Qdrant collection."""

    def __init__(
        self,
        config: SemanticDedupConfig | None = None,
        *,
        embed_fn: EmbedFn | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        cfg = config or SemanticDedupConfig()
        self.collection_name = cfg.collection_name
        self.similarity_threshold = cfg.similarity_threshold
        self._client = (
            client
            if client is not None
            else QdrantClient(url=cfg.qdrant_url or "http://localhost:6333", api_key=cfg.qdrant_api_key, timeout=30.0)
        )
        if embed_fn is not None:
            self._embed_fn = embed_fn
            self.embedding_dimension = cfg.embedding_dimension
        else:
            self._embed_fn, self.embedding_dimension = build_sentence_transformer_embedder(cfg.embedding_model)
        self._collection_ready = False

    def ensure_collection(self) -> None:
        """Ensure the Qdrant deduplication collection exists."""
        if self._collection_ready:
            return
        if not self._client.collection_exists(self.collection_name):
            self._client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=self.embedding_dimension,
                    distance=models.Distance.COSINE,
                ),
            )
            self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name="dataset",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
            self._client.create_payload_index(
                collection_name=self.collection_name,
                field_name="stage",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        self._collection_ready = True

    def _find_best_match(
        self,
        vector: list[float],
        remote_hit: Any | None,
        batch_accepted: list[tuple[str, list[float], int, str]],
    ) -> tuple[str, int, str, float] | None:
        """Return ``(point_id, stage_priority, dataset, score)`` for best match >= threshold."""
        best: tuple[str, int, str, float] | None = None

        if remote_hit is not None:
            payload = remote_hit.payload or {}
            best = (
                str(remote_hit.id),
                int(payload.get("stage_priority", 1)),
                str(payload.get("dataset", "unknown")),
                float(remote_hit.score),
            )

        for pt_id, acc_vec, acc_priority, acc_dataset in batch_accepted:
            sim = _cosine_similarity(vector, acc_vec)
            if sim >= self.similarity_threshold and (best is None or sim > best[3]):
                best = (pt_id, acc_priority, acc_dataset, sim)

        return best

    def deduplicate_records(
        self,
        records: list[dict[str, Any]],
        *,
        dataset_name: str = "default",
        batch_size: int = 64,
    ) -> tuple[list[dict[str, Any]], SemanticDedupStats]:
        """Deduplicate records semantically against Qdrant and intra-batch neighbors."""
        self.ensure_collection()
        stats = SemanticDedupStats(total_records=len(records))
        if not records:
            return [], stats

        kept_by_point_id: dict[str, dict[str, Any]] = {}
        kept_order: list[str] = []

        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            texts = [extract_canonical_text(rec) for rec in batch]
            vectors = [_normalize_vector(vec) for vec in self._embed_fn(texts)]

            query_requests = [
                models.QueryRequest(
                    query=vec,
                    limit=1,
                    score_threshold=self.similarity_threshold,
                    with_payload=True,
                )
                for vec in vectors
            ]
            batch_responses = self._client.query_batch_points(
                collection_name=self.collection_name,
                requests=query_requests,
            )

            batch_accepted: list[tuple[str, list[float], int, str]] = []
            points_to_upsert: list[models.PointStruct] = []

            for rec, vec, resp in zip(batch, vectors, batch_responses, strict=True):
                meta = rec.get("metadata", {}) if isinstance(rec.get("metadata"), dict) else {}
                stage_name = str(meta.get("stage", "supplementary"))
                stats.records_by_stage[stage_name] = stats.records_by_stage.get(stage_name, 0) + 1

                content_hash = compute_primary_hash(rec)
                point_id = deterministic_record_point_id(content_hash)
                incoming_priority = get_stage_priority(rec)
                remote_hit = resp.points[0] if resp.points else None

                match = self._find_best_match(vec, remote_hit, batch_accepted)
                if match is None:
                    kept_by_point_id[point_id] = rec
                    kept_order.append(point_id)
                    batch_accepted.append((point_id, vec, incoming_priority, dataset_name))
                    points_to_upsert.append(
                        models.PointStruct(
                            id=point_id,
                            vector=vec,
                            payload={
                                "content_hash": content_hash,
                                "dataset": dataset_name,
                                "stage": stage_name,
                                "stage_priority": incoming_priority,
                            },
                        )
                    )
                    continue

                matched_id, matched_priority, matched_dataset, score = match
                if incoming_priority > matched_priority:
                    stats.stage_conflicts_resolved += 1
                    stats.duplicate_matches.append(
                        SemanticDuplicateMatch(
                            incoming_hash=content_hash,
                            matched_point_id=matched_id,
                            matched_dataset=matched_dataset,
                            similarity_score=score,
                            action="replaced_lower_stage",
                        )
                    )
                    kept_by_point_id.pop(matched_id, None)
                    kept_by_point_id[matched_id] = rec
                    if matched_id not in kept_order:
                        kept_order.append(matched_id)
                    batch_accepted = [
                        (
                            item_id,
                            vec if item_id == matched_id else item_vec,
                            incoming_priority if item_id == matched_id else item_prio,
                            dataset_name if item_id == matched_id else item_ds,
                        )
                        for item_id, item_vec, item_prio, item_ds in batch_accepted
                    ]
                    points_to_upsert.append(
                        models.PointStruct(
                            id=matched_id,
                            vector=vec,
                            payload={
                                "content_hash": content_hash,
                                "dataset": dataset_name,
                                "stage": stage_name,
                                "stage_priority": incoming_priority,
                            },
                        )
                    )
                else:
                    stats.semantic_duplicates_removed += 1
                    stats.duplicate_matches.append(
                        SemanticDuplicateMatch(
                            incoming_hash=content_hash,
                            matched_point_id=matched_id,
                            matched_dataset=matched_dataset,
                            similarity_score=score,
                            action="dropped",
                        )
                    )

            if points_to_upsert:
                self._client.upsert(collection_name=self.collection_name, points=points_to_upsert)

        deduped = [kept_by_point_id[pid] for pid in kept_order if pid in kept_by_point_id]
        stats.unique_records = len(deduped)
        return deduped, stats


@dataclass(frozen=True)
class JsonlDedupOptions:
    """File-level options for ``deduplicate_jsonl_file``."""

    dataset_name: str | None = None
    report_path: Path | None = None
    batch_size: int = 64
    exact_first: bool = False


def deduplicate_jsonl_file(
    input_path: Path,
    output_path: Path,
    deduplicator: QdrantSemanticDeduplicator,
    options: JsonlDedupOptions | None = None,
) -> SemanticDedupStats:
    """Run Qdrant semantic deduplication on a JSONL file."""
    opts = options or JsonlDedupOptions()
    records: list[dict[str, Any]] = []
    with open(input_path, encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(json.loads(line))

    exact_removed = 0
    exact_conflicts = 0
    original_total = len(records)
    if opts.exact_first and records:
        records, exact_stats = exact_deduplicate_records(records)
        exact_removed = exact_stats.duplicates_removed
        exact_conflicts = exact_stats.stage_conflicts_resolved

    deduped, stats = deduplicator.deduplicate_records(
        records,
        dataset_name=opts.dataset_name or input_path.stem,
        batch_size=opts.batch_size,
    )
    if opts.exact_first:
        stats.total_records = original_total
        stats.semantic_duplicates_removed += exact_removed
        stats.stage_conflicts_resolved += exact_conflicts

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(rec, ensure_ascii=False) + "\n" for rec in deduped)

    if opts.report_path is not None:
        opts.report_path.parent.mkdir(parents=True, exist_ok=True)
        report_payload = {
            "total_records": stats.total_records,
            "unique_records": stats.unique_records,
            "semantic_duplicates_removed": stats.semantic_duplicates_removed,
            "stage_conflicts_resolved": stats.stage_conflicts_resolved,
            "records_by_stage": stats.records_by_stage,
            "duplicate_matches": [
                {
                    "incoming_hash": m.incoming_hash,
                    "matched_point_id": m.matched_point_id,
                    "matched_dataset": m.matched_dataset,
                    "similarity_score": m.similarity_score,
                    "action": m.action,
                }
                for m in stats.duplicate_matches
            ],
        }
        opts.report_path.write_text(json.dumps(report_payload, indent=2) + "\n", encoding="utf-8")

    return stats


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Qdrant semantic dataset deduplication")
    parser.add_argument("--input", type=Path, required=True, help="Input JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="Output JSONL file")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--collection", default=DEFAULT_DEDUP_COLLECTION, help="Qdrant collection name")
    parser.add_argument("--dataset-name", default=None, help="Dataset label stored in Qdrant payload")
    parser.add_argument("--threshold", type=float, default=DEFAULT_SIMILARITY_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--exact-first",
        action="store_true",
        help="Run fast exact-hash stage-aware dedup before Qdrant semantic matching",
    )
    parser.add_argument("--qdrant-url", default=None, help="Override QDRANT_URL")
    parser.add_argument("--local", action="store_true", help="Use http://localhost:6333 without API key")
    parser.add_argument("--memory", action="store_true", help="Use ephemeral in-memory Qdrant client")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.input.exists():
        logger.error(f"Input file not found: {args.input}")
        return 1

    if args.memory:
        client = QdrantClient(":memory:")
        url = None
        api_key = None
    elif args.local:
        client = None
        url = "http://localhost:6333"
        api_key = None
    else:
        client = None
        url = args.qdrant_url or os.environ.get("QDRANT_URL") or os.environ.get("VECTOR_STORE_URL")
        api_key = os.environ.get("QDRANT_API_KEY") or os.environ.get("VECTOR_STORE_API_KEY")

    deduplicator = QdrantSemanticDeduplicator(
        SemanticDedupConfig(
            collection_name=args.collection,
            similarity_threshold=args.threshold,
            qdrant_url=url,
            qdrant_api_key=api_key,
        ),
        client=client,
    )
    stats = deduplicate_jsonl_file(
        args.input,
        args.output,
        deduplicator,
        JsonlDedupOptions(
            dataset_name=args.dataset_name,
            report_path=args.report,
            batch_size=args.batch_size,
            exact_first=args.exact_first,
        ),
    )
    print(
        f"Semantic dedup: {stats.total_records} -> {stats.unique_records} "
        f"(removed={stats.semantic_duplicates_removed}, stage_conflicts={stats.stage_conflicts_resolved})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
