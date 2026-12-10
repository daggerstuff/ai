"""Validation utilities for adapter output records."""

from __future__ import annotations

from typing import Any

from ai.pipelines.data_processing.utils.converters import TASK_TYPES, VALID_LINGUISTIC_STYLES

MIN_MESSAGES = 2


VALID_ROLES = ("system", "user", "assistant")


def _valid_messages(messages: Any) -> bool:
    if not isinstance(messages, list) or len(messages) < MIN_MESSAGES:
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            return False
        if msg.get("role") not in VALID_ROLES:
            return False
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            return False
    roles = {msg["role"] for msg in messages}
    return "user" in roles and "assistant" in roles


def _valid_optional_fields(record: dict[str, Any]) -> bool:
    task_type = record.get("task_type")
    if task_type is not None and task_type not in TASK_TYPES:
        return False
    style = record.get("linguistic_style")
    if style is not None and style not in VALID_LINGUISTIC_STYLES:
        return False
    clinical_reviewed = record.get("clinical_reviewed")
    if clinical_reviewed is not None and not isinstance(clinical_reviewed, bool):
        return False
    demo_tags = record.get("demographic_tags")
    return demo_tags is None or isinstance(demo_tags, list)


def validate_record(record: dict[str, Any]) -> bool:
    """Check if a record meets minimum validity criteria.

    Returns True if valid, False otherwise.
    """
    return _valid_messages(record.get("messages")) and _valid_optional_fields(record)


def filter_valid(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Filter a list of records, returning only valid ones."""
    return [r for r in records if validate_record(r)]
