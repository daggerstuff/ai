from __future__ import annotations

from typing import Protocol, runtime_checkable

from ai.research.base import MemoryScopeParams


@runtime_checkable
class MemoryCategoryCounter(Protocol):
    def count_memories_by_category_scoped(self, *, scope: MemoryScopeParams) -> dict[str, int]: ...


@runtime_checkable
class MemoryCategoryCounterProvider(Protocol):
    queries: MemoryCategoryCounter


def resolve_memory_category_counter(manager) -> MemoryCategoryCounter | None:
    if isinstance(manager, MemoryCategoryCounter):
        return manager
    if isinstance(manager, MemoryCategoryCounterProvider):
        return manager.queries
    return None
