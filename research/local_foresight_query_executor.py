from __future__ import annotations

import sqlite3
from typing import Any

from .foresight_local_adapter import normalize_tags
from .foresight_local_domain import NON_PRIVATE_VISIBILITY_TAGS
from .local_foresight_queries import (
    MemoryScope,
    Page,
    ScopeFilters,
    TagFilter,
    build_fts_query,
)
from .local_foresight_query_builders import (
    base_query,
    build_scope_listing_query,
    build_scoped_search_query,
    documents_source,
    filtered_params,
    filtered_query,
    like_query_value,
)


class LocalForesightQueryExecutor:
    """Execute prepared local memory queries against SQLite."""

    @staticmethod
    def execute_fts_query(
        conn: sqlite3.Connection,
        *,
        bank_id: str,
        fts_query: str,
        fetch_limit: int,
        tag_filter: TagFilter,
    ) -> list[sqlite3.Row]:
        if not fts_query:
            return []
        source = documents_source(fts=True)
        required = normalize_tags(tag_filter.required_tags)
        optional = normalize_tags(tag_filter.tags)
        if not required and not optional:
            query_sql = base_query(fts=True, source=source)
            params: tuple[Any, ...] = (bank_id, fts_query, fetch_limit)
            return conn.execute(query_sql, params).fetchall()

        query_sql = filtered_query(
            fts=True,
            source=source,
            required_tags=required,
            optional_tags=optional,
            optional_match=tag_filter.tags_match,
        )
        params = (
            bank_id,
            fts_query,
            *filtered_params(
                required_tags=required,
                optional_tags=optional,
                optional_match=tag_filter.tags_match,
            ),
            fetch_limit,
        )
        return conn.execute(query_sql, params).fetchall()

    @staticmethod
    def execute_like_query(
        conn: sqlite3.Connection,
        *,
        bank_id: str,
        query: str,
        fetch_limit: int,
        tag_filter: TagFilter,
    ) -> list[sqlite3.Row]:
        like = like_query_value(query)
        source = documents_source(fts=False)
        required = normalize_tags(tag_filter.required_tags)
        optional = normalize_tags(tag_filter.tags)
        if not required and not optional:
            query_sql = base_query(fts=False, source=source)
            params: tuple[Any, ...] = (bank_id, like, fetch_limit)
            return conn.execute(query_sql, params).fetchall()

        query_sql = filtered_query(
            fts=False,
            source=source,
            required_tags=required,
            optional_tags=optional,
            optional_match=tag_filter.tags_match,
        )
        params = (
            bank_id,
            like,
            *filtered_params(
                required_tags=required,
                optional_tags=optional,
                optional_match=tag_filter.tags_match,
            ),
            fetch_limit,
        )
        return conn.execute(query_sql, params).fetchall()

    @staticmethod
    def execute_scoped_search_query(
        conn: sqlite3.Connection,
        *,
        bank_id: str,
        scope: MemoryScope,
        query: str,
        page: Page,
    ) -> list[sqlite3.Row]:
        fts_query = build_fts_query(query)
        fts = bool(fts_query)
        query_value = fts_query if fts else like_query_value(query)
        filters = scope.filters(
            required_filter_tags=scope.required_filter_tags(),
            non_private_visibility_tags=NON_PRIVATE_VISIBILITY_TAGS,
        )
        built_query = build_scoped_search_query(
            fts=fts,
            user_id=scope.user_id,
            filters=filters,
            page=page,
            leading_params=[bank_id, query_value],
        )
        return conn.execute(built_query.sql, built_query.params).fetchall()

    @staticmethod
    def execute_scope_query(
        conn: sqlite3.Connection,
        *,
        bank_id: str,
        scope: MemoryScope,
        filters: ScopeFilters,
        page: Page,
    ) -> list[sqlite3.Row]:
        built_query = build_scope_listing_query(
            bank_id=bank_id,
            user_id=scope.user_id,
            filters=filters,
            page=page,
        )
        return conn.execute(built_query.sql, built_query.params).fetchall()
