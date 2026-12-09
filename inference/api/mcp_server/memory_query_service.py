from __future__ import annotations

from typing import Any, cast

from ai.research.base import (
    CategoryScopedMemoryManager,
    ForesightCompatibleMemoryManager,
    MemoryScopeParams,
    RecallOptions,
    ScopedMemoryManager,
    ScopedMemoryQuery,
)


def get_scoped_memories(
    manager: ScopedMemoryManager,
    *,
    query: ScopedMemoryQuery,
) -> list[dict[str, Any]]:
    result = manager.get_all_memories_scoped(query=query)
    if isinstance(result, dict) and "results" in result:
        return cast(dict[str, Any], result)["results"]
    return result or []


def recall_memories_for_user(
    manager: ForesightCompatibleMemoryManager,
    *,
    bank_id: str,
    user_id: str,
    options: RecallOptions,
) -> dict[str, Any]:
    resolved = RecallOptions(
        query=options.query,
        limit=options.limit,
        tags=options.tags,
        tags_match=options.tags_match or "any",
    )
    return manager.recall_for_user(bank_id, user_id=user_id, options=resolved)


def get_scoped_memory_stats(
    manager: CategoryScopedMemoryManager,
    *,
    scope: MemoryScopeParams,
) -> dict[str, int]:
    category_counts = manager.count_memories_by_category_scoped(scope=scope)
    return {str(category): int(count) for category, count in dict(category_counts or {}).items()}
