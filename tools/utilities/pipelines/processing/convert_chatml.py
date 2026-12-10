"""Convert common message schemas to ChatML-style sequences."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_records_from_path(path: Path) -> list[dict[str, Any]]:
    """Load dict records from a JSON array or JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if text.startswith("["):
        parsed = json.loads(text)
        return [item for item in parsed if isinstance(item, dict)] if isinstance(parsed, list) else []

    records: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
            if isinstance(payload, dict):
                records.append(payload)
        except json.JSONDecodeError:
            continue
    return records


def _format_chatml_messages(messages: Any, system_prompt: str) -> list[dict[str, str]]:
    """Convert raw message entries into normalized ChatML message dicts."""
    chatml_messages: list[dict[str, str]] = []
    if system_prompt:
        chatml_messages.append({"role": "system", "content": system_prompt})
    if not isinstance(messages, list):
        return chatml_messages

    valid_roles = {"system", "user", "assistant", "therapist", "client"}
    for item in messages:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role", "assistant")).lower()
        if role not in valid_roles:
            role = "user"
        chatml_messages.append(
            {
                "role": "user" if role in {"client", "user"} else "assistant",
                "content": str(item.get("content", "")),
            }
        )
    return chatml_messages


def convert_to_chatml(
    data: list[dict[str, Any]] | str | Path,
    *,
    system_prompt: str = "You are a therapeutic conversation assistant.",
) -> list[dict[str, Any]]:
    """Convert raw message batches into a ChatML-like format.

    Input can be:
    - a list of dict records with `messages`
    - a filesystem path to a JSON or JSONL file
    """
    if isinstance(data, (str, Path)):
        records = _load_records_from_path(Path(data))
    else:
        records = [entry for entry in data if isinstance(entry, dict)]

    output: list[dict[str, Any]] = []
    for record in records:
        chatml_messages = _format_chatml_messages(record.get("messages", []), system_prompt)
        output.append(
            {
                **{k: v for k, v in record.items() if k != "messages"},
                "chatml_messages": chatml_messages,
                "chatml_length": len(chatml_messages),
            }
        )

    return output


__all__ = ["convert_to_chatml"]
