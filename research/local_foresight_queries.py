from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from .foresight_local_adapter import encode_tags_json, normalize_tags


def query_tokens(query: str) -> list[str]:
    return [token for token in query.replace('"', " ").split() if token]


def build_fts_query(query: str) -> str:
    tokens = query_tokens(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens)


def build_tag_filter(
    *,
    bank_id: str,
    column_alias: str,
    tags: list[str],
    tags_match: str,
) -> tuple[str, list[str | int]]:
    normalized_tags = normalize_tags(tags)
    if not normalized_tags:
        return "", []

    tags_json = encode_tags_json(normalized_tags)
    params: list[str | int] = [bank_id, tags_json]
    if tags_match == "all":
        params.append(len(normalized_tags))
        return (
            f" AND {column_alias}.id IN ("
            f"SELECT document_id FROM document_tags "
            f"WHERE bank_id = ? AND tag IN (SELECT value FROM json_each(?)) "
            f"GROUP BY document_id HAVING COUNT(DISTINCT tag) = ?)",
            params,
        )

    return (
        f" AND {column_alias}.id IN ("
        f"SELECT document_id FROM document_tags "
        f"WHERE bank_id = ? AND tag IN (SELECT value FROM json_each(?)))",
        params,
    )


@dataclass(frozen=True)
class Page:
    """Pagination window for scoped document queries."""

    limit: int
    offset: int = 0


@dataclass(frozen=True)
class TagFilter:
    """Tag predicates for recall queries."""

    tags: tuple[str, ...] = ()
    required_tags: tuple[str, ...] = ()
    tags_match: str = "any"


@dataclass(frozen=True)
class MemoryScope:
    """User visibility scope shared by scoped document/memory queries."""

    user_id: str
    org_id: str | None = None
    project_id: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    run_id: str | None = None
    include_shared: bool = True
    category: str | None = None
    tags: tuple[str, ...] | None = None
    scope: str | None = None
    retention: str | None = None

    def visibility_tags(self) -> list[str]:
        tags: list[str] = []
        for value, prefix in (
            (self.org_id, "org_id"),
            (self.project_id, "project_id"),
            (self.session_id, "session_id"),
            (self.agent_id, "agent_id"),
            (self.run_id, "run_id"),
        ):
            if value:
                tags.append(f"{prefix}:{value}")
        return normalize_tags(tags)

    def required_filter_tags(self) -> list[str]:
        """Build required document_tags entries for category, scope, retention, and tags."""
        required = [*normalize_tags(self.tags)]
        if self.category:
            required.append(f"category:{self.category}")
        if self.scope:
            required.append(f"scope:{self.scope}")
        if self.retention:
            required.append(f"retention:{self.retention}")
        return normalize_tags(required)

    def filters(
        self,
        *,
        required_filter_tags: Iterable[str] | None = None,
        non_private_visibility_tags: Iterable[str] | None = None,
    ) -> ScopeFilters:
        return ScopeFilters(
            required_scope_tags=tuple(self.visibility_tags()),
            required_filter_tags=tuple(required_filter_tags or ()),
            include_shared=self.include_shared,
            non_private_visibility_tags=(
                tuple(non_private_visibility_tags) if non_private_visibility_tags is not None else None
            ),
        )


@dataclass(frozen=True)
class ScopeFilters:
    """SQL scope predicates shared by scoped query builders."""

    required_scope_tags: tuple[str, ...] = ()
    required_filter_tags: tuple[str, ...] = ()
    include_shared: bool = True
    non_private_visibility_tags: tuple[str, ...] | None = None


@dataclass(frozen=True)
class DocumentPayload:
    """Document fields written by the upsert transaction."""

    document_id: str
    content: str
    context: str | None
    tags: Iterable[str] | None
