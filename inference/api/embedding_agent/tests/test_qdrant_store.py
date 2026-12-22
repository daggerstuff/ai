"""Tests for QdrantKnowledgeStore and EmbeddingAgentService Qdrant integration."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from ai.inference.api.embedding_agent.app import create_app
from ai.inference.api.embedding_agent.models import (
    EmbeddingAgentConfig,
    EmbeddingModel,
    KnowledgeItemInput,
    KnowledgeType,
    KnowledgeUpsertRequest,
    SimilaritySearchRequest,
)
from ai.inference.api.embedding_agent.qdrant_store import QdrantKnowledgeStore
from ai.inference.api.embedding_agent.service import EmbeddingAgentService

EXPECTED_INITIAL_COUNT = 2
HTTP_OK = 200


def _build_memory_service() -> EmbeddingAgentService:
    config = EmbeddingAgentConfig(
        model_name=EmbeddingModel.MINILM_L6_V2,
        embedding_dimension=384,
        use_gpu=False,
    )
    store = QdrantKnowledgeStore(
        collection_name="test_clinical_knowledge",
        embedding_dimension=config.embedding_dimension,
        client=QdrantClient(":memory:"),
    )
    return EmbeddingAgentService(
        config=config,
        project_root=Path(__file__).parent.parent.parent.parent,
        qdrant_store=store,
    )


def test_qdrant_upsert_and_filtered_search() -> None:
    service = _build_memory_service()
    try:
        upsert_resp = service.upsert_knowledge_items(
            KnowledgeUpsertRequest(
                items=[
                    KnowledgeItemInput(
                        item_id="cbt-1",
                        content="Cognitive behavioral therapy focuses on reframing unhelpful thought patterns.",
                        knowledge_type=KnowledgeType.THERAPEUTIC_TECHNIQUE,
                        source="clinical_manual",
                        metadata={"chapter": "cbt"},
                    ),
                    KnowledgeItemInput(
                        item_id="dsm-1",
                        content="Major depressive disorder diagnostic criteria include persistent low mood.",
                        knowledge_type=KnowledgeType.DSM5,
                        source="dsm5_guide",
                        metadata={"code": "F32"},
                    ),
                ]
            )
        )
        assert upsert_resp.upserted_count == EXPECTED_INITIAL_COUNT
        assert upsert_resp.backend == "qdrant"
        assert upsert_resp.collection == "test_clinical_knowledge"

        status_info = service.get_status()
        assert status_info.qdrant_enabled is True
        assert status_info.qdrant_collection == "test_clinical_knowledge"
        assert status_info.knowledge_items_count == EXPECTED_INITIAL_COUNT

        search_resp = service.search_similar(
            SimilaritySearchRequest(
                query="cognitive reframing techniques in therapy",
                top_k=5,
                knowledge_types=[KnowledgeType.THERAPEUTIC_TECHNIQUE],
            )
        )
        assert search_resp.total_searched == EXPECTED_INITIAL_COUNT
        assert len(search_resp.matches) == 1
        assert search_resp.matches[0].item_id == "cbt-1"
        assert search_resp.matches[0].metadata == {"chapter": "cbt"}
    finally:
        service.shutdown()


def test_qdrant_upsert_api_endpoint() -> None:
    service = _build_memory_service()
    app = create_app(
        config=service.config,
        project_root=service.project_root,
    )
    app.state.embedding_service = service
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/embeddings/knowledge/upsert",
                json={
                    "items": [
                        {
                            "item_id": "api-item-1",
                            "content": "Mindfulness-based stress reduction supports emotional regulation.",
                            "knowledge_type": "clinical",
                            "source": "api_test",
                        }
                    ]
                },
            )
            assert resp.status_code == HTTP_OK
            body = resp.json()
            assert body["upserted_count"] == 1
            assert body["backend"] == "qdrant"

            search_resp = client.post(
                "/api/v1/embeddings/search",
                json={"query": "mindfulness emotional regulation", "top_k": 3},
            )
            assert search_resp.status_code == HTTP_OK
            matches = search_resp.json()["matches"]
            assert any(m["item_id"] == "api-item-1" for m in matches)
    finally:
        service.shutdown()
