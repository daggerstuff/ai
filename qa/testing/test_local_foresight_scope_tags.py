"""Scoped listing queries must count distinct tags, not supplied duplicates."""

from __future__ import annotations

import json

from ai.research.local_foresight_queries import MemoryScope, Page
from ai.research.local_foresight_repository import LocalForesightRepository

BANK_ID = "bank-1"
USER_ID = "user-1"


def _write_note(repo: LocalForesightRepository) -> None:
    repo.upsert_document(
        bank_id=BANK_ID,
        document_id="doc-1",
        content="a scoped note",
        context=json.dumps({"user_id": USER_ID}),
        tags=["category:notes"],
    )


def test_scope_listing_matches_category_without_a_duplicate_tag(tmp_path):
    repo = LocalForesightRepository(str(tmp_path / "memory.sqlite"))
    try:
        _write_note(repo)
        documents = repo.list_documents_for_scope(
            BANK_ID,
            scope=MemoryScope(user_id=USER_ID, category="notes"),
            page=Page(limit=10),
        )
    finally:
        repo.close()

    assert [document["id"] for document in documents] == ["doc-1"]


def test_scope_listing_matches_category_and_equivalent_tag(tmp_path):
    repo = LocalForesightRepository(str(tmp_path / "memory.sqlite"))
    try:
        _write_note(repo)
        documents = repo.list_documents_for_scope(
            BANK_ID,
            scope=MemoryScope(user_id=USER_ID, category="notes", tags=("category:notes",)),
            page=Page(limit=10),
        )
    finally:
        repo.close()

    assert [document["id"] for document in documents] == ["doc-1"]
