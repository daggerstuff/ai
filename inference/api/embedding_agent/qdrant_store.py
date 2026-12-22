"""Qdrant-backed persistent vector store for EmbeddingAgentService."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient, models

from .models import KnowledgeType, SimilarityMatch

logger = logging.getLogger(__name__)

_POINT_NAMESPACE = uuid.UUID("6ba7b811-9dad-11d1-80b4-00c04fd430c8")


@dataclass(frozen=True)
class KnowledgeUpsertRecord:
    """Single knowledge item ready to persist into Qdrant."""

    item_id: str
    content: str
    embedding: list[float]
    knowledge_type: KnowledgeType = KnowledgeType.GENERAL
    source: str = "unknown"
    metadata: dict[str, Any] = field(default_factory=dict)


def deterministic_knowledge_point_id(item_id: str) -> str:
    """Map an arbitrary string item ID to a deterministic UUID for Qdrant."""
    return str(uuid.uuid5(_POINT_NAMESPACE, f"embedding-agent:{item_id}"))


class QdrantKnowledgeStore:
    """Persistent vector store for clinical and reference knowledge items."""

    def __init__(
        self,
        *,
        url: str | None = None,
        api_key: str | None = None,
        collection_name: str = "pixelated_clinical_knowledge",
        embedding_dimension: int = 384,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.embedding_dimension = embedding_dimension
        self._client = client if client is not None else QdrantClient(url=url, api_key=api_key, timeout=30.0)
        self._collection_ready = False

    def ensure_collection(self) -> None:
        """Create the target collection and payload indexes if missing."""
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
                field_name="knowledge_type",
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        self._collection_ready = True

    def upsert_items(self, records: list[KnowledgeUpsertRecord], *, batch_size: int = 64) -> int:
        """Upsert knowledge records in batches and return number of upserted items."""
        if not records:
            return 0
        self.ensure_collection()
        total = 0
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            points = [
                models.PointStruct(
                    id=deterministic_knowledge_point_id(rec.item_id),
                    vector=rec.embedding,
                    payload={
                        "item_id": rec.item_id,
                        "content": rec.content,
                        "knowledge_type": rec.knowledge_type.value,
                        "source": rec.source,
                        "metadata": rec.metadata,
                    },
                )
                for rec in batch
            ]
            self._client.upsert(collection_name=self.collection_name, points=points)
            total += len(points)
        return total

    def search(
        self,
        *,
        query_vector: list[float],
        top_k: int = 10,
        knowledge_types: list[KnowledgeType] | None = None,
        min_similarity: float = 0.0,
        include_metadata: bool = True,
    ) -> list[SimilarityMatch]:
        """Search Qdrant for the top-k most similar knowledge items."""
        if not self._client.collection_exists(self.collection_name):
            return []

        query_filter: models.Filter | None = None
        if knowledge_types:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(
                        key="knowledge_type",
                        match=models.MatchAny(any=[kt.value for kt in knowledge_types]),
                    )
                ]
            )

        response = self._client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
            score_threshold=min_similarity if min_similarity > 0.0 else None,
            with_payload=True,
        )

        matches: list[SimilarityMatch] = []
        for hit in response.points:
            payload = hit.payload or {}
            raw_type = str(payload.get("knowledge_type", KnowledgeType.GENERAL.value))
            try:
                knowledge_type = KnowledgeType(raw_type)
            except ValueError:
                knowledge_type = KnowledgeType.GENERAL
            score = max(0.0, min(1.0, float(hit.score)))
            matches.append(
                SimilarityMatch(
                    item_id=str(payload.get("item_id", hit.id)),
                    content=str(payload.get("content", ""))[:500],
                    similarity_score=score,
                    knowledge_type=knowledge_type,
                    source=str(payload.get("source", "unknown")),
                    metadata=payload.get("metadata", {}) if include_metadata else None,
                )
            )
        return matches

    def count(self) -> int:
        """Return number of stored points in the collection."""
        if not self._client.collection_exists(self.collection_name):
            return 0
        return int(self._client.count(collection_name=self.collection_name, exact=True).count)

    def close(self) -> None:
        """Close the underlying Qdrant client if supported."""
        close_fn = getattr(self._client, "close", None)
        if callable(close_fn):
            close_fn()
