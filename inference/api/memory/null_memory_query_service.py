from __future__ import annotations

from typing import Any

from ai.inference.api.mcp_server.memory_scope import MemoryScope
from ai.research.base import MemoryScopeParams, ScopedMemoryQuery, ScopedSearchQuery
from ai.research.local_memory_adapter import normalize_tags

from .null_memory_cache import NullMemoryCategoryCountCache
from .null_memory_repository import NullMemoryRepository
from .scoped_memory_records import (
    scoped_category_counts_from_records,
    scoped_memories_from_records,
)


def _scope_from_params(params: MemoryScopeParams) -> MemoryScope:
    return MemoryScope(
        user_id=params.user_id,
        org_id=params.org_id,
        project_id=params.project_id,
        agent_id=params.agent_id,
        run_id=params.run_id,
        session_id=params.session_id,
        include_shared=params.include_shared,
    )


class NullMemoryQueryService:
    """Scoped query helpers layered on top of NullMemoryStore."""

    def __init__(self, store: NullMemoryRepository) -> None:
        self.store = store
        self._category_count_cache = NullMemoryCategoryCountCache(max_entries=64)

    def scoped_memories(
        self,
        *,
        records: list[dict[str, Any]],
        scope: MemoryScope,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        return scoped_memories_from_records(
            records=records,
            scope=scope,
            limit=limit,
        )

    def recall_records(
        self,
        *,
        query: str,
        user_id: str,
        tags: list[str] | None,
        tags_match: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        requested_tags = normalize_tags(tags)
        normalized_tags_match = (tags_match or "any").lower()
        if normalized_tags_match not in {"any", "all"}:
            normalized_tags_match = "any"
        matches: list[dict[str, Any]] = []
        for memory in self.search_memories(
            query=query,
            user_id=user_id,
            tags=requested_tags,
            tags_match=normalized_tags_match,
            limit=limit,
        ):
            memory_tags = normalize_tags((memory.get("metadata") or {}).get("tags", []))
            matches.append(
                {
                    "document_id": memory["id"],
                    "text": memory["content"],
                    "tags": memory_tags,
                }
            )
            if len(matches) >= limit:
                break
        return matches

    def get_all_memories(
        self,
        *,
        user_id: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        return self.store.list_records(user_id=user_id)[:limit]

    def search_memories(
        self,
        *,
        query: str,
        user_id: str,
        tags: list[str] | None = None,
        tags_match: str = "any",
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return self.store.search_records(
            query=query,
            user_id=user_id,
            tags=tags,
            tags_match=tags_match,
        )[:limit]

    def _filter_by_facets(
        self,
        records: list[dict[str, Any]],
        *,
        category: str | None,
        tags: list[str] | None,
        scope: str | None = None,
        retention: str | None = None,
    ) -> list[dict[str, Any]]:
        if not category and not tags and not scope and not retention:
            return records
        filtered: list[dict[str, Any]] = []
        for record in records:
            metadata = record.get("metadata") or {}
            if category and metadata.get("category") != category:
                continue
            if scope and metadata.get("scope") != scope:
                continue
            if retention and metadata.get("retention") != retention:
                continue
            if tags:
                record_tags = normalize_tags(metadata.get("tags") or [])
                if not set(tags).issubset(set(record_tags)):
                    continue
            filtered.append(record)
        return filtered

    def get_all_memories_scoped(self, *, query: ScopedMemoryQuery) -> list[dict[str, Any]]:
        records = self.store.list_records(user_id=query.user_id)
        records = self._filter_by_facets(
            records,
            category=query.category,
            tags=query.tags,
            scope=query.scope,
            retention=query.retention,
        )
        scoped = self.scoped_memories(
            records=records,
            scope=_scope_from_params(query),
            limit=query.offset + query.limit,
        )
        return scoped[query.offset : query.offset + query.limit]

    def search_memories_scoped(self, *, search: ScopedSearchQuery) -> list[dict[str, Any]]:
        records = self.store.search_records(query=search.text, user_id=search.user_id)
        records = self._filter_by_facets(
            records,
            category=search.category,
            tags=search.tags,
            scope=search.scope,
            retention=search.retention,
        )
        scoped = self.scoped_memories(
            records=records,
            scope=_scope_from_params(search),
            limit=search.offset + search.limit,
        )
        return scoped[search.offset : search.offset + search.limit]

    def count_records_by_category(self, *, scope: MemoryScopeParams) -> dict[str, int]:
        cache_key = (
            self.store.user_revision(scope.user_id),
            scope.user_id,
            scope.org_id,
            scope.project_id,
            scope.session_id,
            scope.agent_id,
            scope.run_id,
            scope.include_shared,
        )
        cached = self._category_count_cache.get(cache_key)
        if cached is not None:
            return cached
        if (
            scope.org_id is None
            and scope.project_id is None
            and scope.session_id is None
            and scope.agent_id is None
            and scope.run_id is None
            and scope.include_shared
        ):
            categories = self.store.get_category_counts(user_id=scope.user_id)
        else:
            categories = scoped_category_counts_from_records(
                records=self.store.list_records(user_id=scope.user_id),
                scope=_scope_from_params(scope),
            )
        self._category_count_cache.put(cache_key, value=categories)
        return categories

    def count_memories_by_category_scoped(self, *, scope: MemoryScopeParams) -> dict[str, int]:
        return self.count_records_by_category(scope=scope)
