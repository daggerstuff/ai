from __future__ import annotations

from typing import Any

from ai.inference.api.mcp_server.memory_scope import MemoryScope, _scope_matches, filter_memories_by_scope


def scoped_memories_from_records(
    *,
    records: list[dict[str, Any]],
    scope: MemoryScope,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    return filter_memories_by_scope(
        scope=scope,
        memories=records,
        limit=limit,
    )


def scoped_category_counts_from_records(
    *,
    records: list[dict[str, Any]],
    scope: MemoryScope,
) -> dict[str, int]:
    categories: dict[str, int] = {}
    for record in records:
        metadata = record.get("metadata") or {}
        if not _scope_matches(scope, metadata):
            continue
        category = metadata.get("category", "general")
        categories[category] = categories.get(category, 0) + 1
    return categories
