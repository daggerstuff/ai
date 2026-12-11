from __future__ import annotations

from typing import Any

from .base import MemoryScopeParams, ScopedMemoryQuery, ScopedSearchQuery
from .foresight_local_adapter import memory_record_from_storage
from .local_foresight_queries import MemoryScope, Page
from .local_foresight_repository import LocalForesightRepository


class LocalForesightMemoryQueryService:
    """Read/query operations for user-scoped local memories."""

    def __init__(
        self,
        *,
        default_bank_id: str,
        repository: LocalForesightRepository,
    ) -> None:
        self.default_bank_id = default_bank_id
        self.repository = repository

    def get_all_memories(self, *, user_id: str, limit: int = 100) -> list[dict[str, Any]]:
        records = self.repository.list_documents_for_user(
            self.default_bank_id,
            user_id=user_id,
            limit=limit,
            offset=0,
        )
        return [memory_record_from_storage(record) for record in records]

    def get_all_memories_scoped(self, *, query: ScopedMemoryQuery) -> list[dict[str, Any]]:
        records = self.repository.list_documents_for_scope(
            self.default_bank_id,
            scope=self._memory_scope(query),
            page=Page(limit=query.limit, offset=query.offset),
        )
        return [memory_record_from_storage(record) for record in records]

    def get_memories_by_category(
        self,
        *,
        user_id: str,
        category: str,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        records = self.repository.list_documents_for_user_by_category(
            self.default_bank_id,
            user_id=user_id,
            category=category,
            limit=limit,
            offset=0,
        )
        return [memory_record_from_storage(record) for record in records]

    def search_memories_scoped(self, *, search: ScopedSearchQuery) -> list[dict[str, Any]]:
        records = self.repository.search_documents_for_scope(
            self.default_bank_id,
            scope=self._memory_scope(search),
            query=search.text,
            page=Page(limit=search.limit, offset=search.offset),
        )
        return [memory_record_from_storage(record) for record in records]

    def count_memories_by_category_scoped(self, *, scope: MemoryScopeParams) -> dict[str, int]:
        return self.repository.count_documents_by_category_for_scope(
            self.default_bank_id,
            scope=self._memory_scope(scope),
        )

    @staticmethod
    def _memory_scope(params: MemoryScopeParams) -> MemoryScope:
        raw_tags = getattr(params, "tags", None) or ()
        prefixed_tags = tuple(
            tag if tag.startswith("tag:") else f"tag:{tag}" for tag in raw_tags if isinstance(tag, str) and tag
        )
        return MemoryScope(
            user_id=params.user_id,
            org_id=params.org_id,
            project_id=params.project_id,
            session_id=params.session_id,
            agent_id=params.agent_id,
            run_id=params.run_id,
            include_shared=params.include_shared,
            category=getattr(params, "category", None),
            tags=prefixed_tags or None,
            scope=getattr(params, "scope", None),
            retention=getattr(params, "retention", None),
        )
