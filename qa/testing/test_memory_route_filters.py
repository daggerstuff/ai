"""End-to-end tests for scope, retention, category, tags, and offset filters on memory HTTP routes."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from ai.inference.api.mcp_server import routes
from ai.inference.api.mcp_server.memory_auth import MemoryAccessContext, MemoryActorPolicy
from ai.inference.api.memory.null_memory import NullMemoryManager
from ai.research.local_foresight_manager import LocalForesightMemoryManager
from ai.research.schema import ConsentGate


def _build_client(manager_factory, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(
        routes.memory,
        "authorize_memory_access",
        lambda **_kwargs: MemoryAccessContext(
            actor_id="product-gateway",
            policy=MemoryActorPolicy(allow_any_user=True),
        ),
    )
    app = FastAPI()
    app.include_router(routes.create_mcp_router(manager_factory))
    return TestClient(app)


def _seed_memories(client: TestClient, *, user_id: str = "user-1") -> dict[str, str]:
    headers = {"x-memory-user-id": user_id}
    entries = [
        (
            "m1",
            {
                "content": "grief alpha therapy reflection",
                "user_id": user_id,
                "category": "fact",
                "metadata": {"tags": ["a", "b"], "scope": "session", "retention": "short_term"},
            },
        ),
        (
            "m2",
            {
                "content": "grief beta therapy reflection",
                "user_id": user_id,
                "category": "fact",
                "metadata": {"tags": ["a", "b"], "scope": "session", "retention": "short_term"},
            },
        ),
        (
            "m3",
            {
                "content": "grief gamma long term arc",
                "user_id": user_id,
                "category": "fact",
                "metadata": {"tags": ["a", "c"], "scope": "arc", "retention": "long_term"},
            },
        ),
        (
            "m4",
            {
                "content": "grief delta preference note",
                "user_id": user_id,
                "category": "preference",
                "metadata": {"tags": ["a", "b"], "scope": "session", "retention": "short_term"},
            },
        ),
    ]
    ids: dict[str, str] = {}
    for key, payload in entries:
        response = client.post("/api/memory/add", json=payload, headers=headers)
        assert response.status_code == 200, response.text
        ids[key] = response.json()["memory_id"]
    return ids


@pytest.mark.parametrize("backend", ["local_foresight", "null_memory"])
def test_search_and_list_respect_category_tags_scope_retention_and_offset(
    backend: str,
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manager: LocalForesightMemoryManager | NullMemoryManager
    if backend == "local_foresight":
        manager = LocalForesightMemoryManager(db_path=str(tmp_path / "memory.sqlite"))
        manager.writes.consent_gate.grant_consent("user-1", ConsentGate.OPEN)
    else:
        manager = NullMemoryManager()

    try:
        client = _build_client(lambda: manager, monkeypatch)
        ids = _seed_memories(client)
        headers = {"x-memory-user-id": "user-1"}

        # Search page 1 & page 2 with all filters
        page1 = client.post(
            "/api/memory/search",
            json={
                "query": "grief",
                "user_id": "user-1",
                "limit": 1,
                "offset": 0,
                "category": "fact",
                "tags": ["a", "b"],
                "scope": "session",
                "retention": "short_term",
            },
            headers=headers,
        )
        assert page1.status_code == 200
        page1_ids = [item["id"] for item in page1.json()["memories"]]
        assert len(page1_ids) == 1
        assert page1_ids[0] in {ids["m1"], ids["m2"]}

        page2 = client.post(
            "/api/memory/search",
            json={
                "query": "grief",
                "user_id": "user-1",
                "limit": 1,
                "offset": 1,
                "category": "fact",
                "tags": ["a", "b"],
                "scope": "session",
                "retention": "short_term",
            },
            headers=headers,
        )
        assert page2.status_code == 200
        page2_ids = [item["id"] for item in page2.json()["memories"]]
        assert len(page2_ids) == 1
        assert page2_ids[0] in {ids["m1"], ids["m2"]}
        assert page2_ids[0] != page1_ids[0]

        # Empty query search (LIKE fallback path) must also enforce scope & retention
        arc_search = client.post(
            "/api/memory/search",
            json={
                "query": "",
                "user_id": "user-1",
                "limit": 10,
                "offset": 0,
                "scope": "arc",
                "retention": "long_term",
            },
            headers=headers,
        )
        assert arc_search.status_code == 200
        assert [item["id"] for item in arc_search.json()["memories"]] == [ids["m3"]]

        # List endpoint using repeated `tag` query params (as InternalMemoryServiceClient sends)
        list_page1 = client.get(
            "/api/memory/all/user-1",
            params=[
                ("limit", "1"),
                ("offset", "0"),
                ("category", "fact"),
                ("tag", "a"),
                ("tag", "b"),
                ("scope", "session"),
                ("retention", "short_term"),
            ],
            headers=headers,
        )
        assert list_page1.status_code == 200
        list_page1_ids = [item["id"] for item in list_page1.json()["memories"]]
        assert len(list_page1_ids) == 1
        assert list_page1_ids[0] in {ids["m1"], ids["m2"]}

        list_page2 = client.get(
            "/api/memory/all/user-1",
            params=[
                ("limit", "1"),
                ("offset", "1"),
                ("category", "fact"),
                ("tag", "a"),
                ("tag", "b"),
                ("scope", "session"),
                ("retention", "short_term"),
            ],
            headers=headers,
        )
        assert list_page2.status_code == 200
        list_page2_ids = [item["id"] for item in list_page2.json()["memories"]]
        assert len(list_page2_ids) == 1
        assert list_page2_ids[0] in {ids["m1"], ids["m2"]}
        assert list_page2_ids[0] != list_page1_ids[0]

        # List filtered by scope + retention alone
        arc_list = client.get(
            "/api/memory/all/user-1",
            params={"scope": "arc", "retention": "long_term"},
            headers=headers,
        )
        assert arc_list.status_code == 200
        assert [item["id"] for item in arc_list.json()["memories"]] == [ids["m3"]]

        invalid_offset = client.get(
            "/api/memory/all/user-1",
            params={"offset": "-1"},
            headers=headers,
        )
        assert invalid_offset.status_code == 422
    finally:
        manager.close()


def test_fallback_basic_searcher_applies_facet_filters_and_offset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class BasicOnlySearcher:
        def search_memories(self, query: str, user_id: str, limit: int = 10):
            del query, user_id
            items = [
                {
                    "id": "b1",
                    "content": "note 1",
                    "metadata": {
                        "visibility": "private",
                        "category": "fact",
                        "tags": ["x", "y"],
                        "scope": "session",
                        "retention": "short_term",
                    },
                },
                {
                    "id": "b2",
                    "content": "note 2",
                    "metadata": {
                        "visibility": "private",
                        "category": "preference",
                        "tags": ["x", "y"],
                        "scope": "session",
                        "retention": "short_term",
                    },
                },
                {
                    "id": "b3",
                    "content": "note 3",
                    "metadata": {
                        "visibility": "private",
                        "category": "fact",
                        "tags": ["x", "y"],
                        "scope": "session",
                        "retention": "short_term",
                    },
                },
            ]
            return items[:limit]

    client = _build_client(BasicOnlySearcher, monkeypatch)
    response = client.post(
        "/api/memory/search",
        json={
            "query": "note",
            "user_id": "user-1",
            "limit": 1,
            "offset": 1,
            "category": "fact",
            "tags": ["x", "y"],
            "scope": "session",
            "retention": "short_term",
        },
        headers={"x-memory-user-id": "user-1"},
    )
    assert response.status_code == 200
    assert [item["id"] for item in response.json()["memories"]] == ["b3"]
