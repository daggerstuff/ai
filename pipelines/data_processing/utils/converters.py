"""Standardized ChatML output schema and converter utilities for dataset adapters."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Extended task types beyond MentalHealthTaskType enum
TASK_TYPES = {
    "text_classification",
    "patient_simulation",
    "symptom_classification",
    "severity_estimation",
    "therapy_response_generation",
    "risk_assessment",
    "empathy_scoring",
    "dpo_preference",
    "adversarial_safety",
}

VALID_ROLES = {"system", "user", "assistant"}
VALID_LINGUISTIC_STYLES = {"formal", "informal", "mixed"}


@dataclass(frozen=True)
class ChatMLMeta:
    """Shared metadata attached to every emitted ChatML record."""

    source: str
    system_prompt: str | None = None
    task_type: str = "therapy_response_generation"
    diagnostic_tag: str | None = None
    demographic_tags: list[str] | None = None
    linguistic_style: str = "mixed"
    extra_fields: dict[str, Any] | None = None

    def build_record(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        record: dict[str, Any] = {
            "messages": messages,
            "source": self.source,
            "task_type": self.task_type,
            "diagnostic_tag": self.diagnostic_tag,
            "demographic_tags": self.demographic_tags or [],
            "linguistic_style": self.linguistic_style,
            "clinical_reviewed": False,
        }
        if self.extra_fields:
            record.update(self.extra_fields)
        return record

    def with_system(self, messages: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.system_prompt:
            return [{"role": "system", "content": self.system_prompt}, *messages]
        return messages


@dataclass(frozen=True)
class ConversationSpec:
    """How to locate turns and map speakers inside a conversation dict."""

    turns_keys: tuple[str, ...]
    speaker_key: str
    utterance_key: str
    user_role: str
    assistant_role: str
    utterance_fallback_key: str | None = None
    role_map: dict[str, str] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        normalized_user = self.user_role.strip().casefold()
        normalized_assistant = self.assistant_role.strip().casefold()
        if not normalized_user or not normalized_assistant or normalized_user == normalized_assistant:
            raise ValueError("user_role and assistant_role must be distinct non-empty speaker values")
        object.__setattr__(self, "role_map", {normalized_user: "user", normalized_assistant: "assistant"})


JSON_CONVERSATION_SPEC = ConversationSpec(
    turns_keys=("dialog", "turns", "conversation"),
    speaker_key="speaker",
    utterance_key="utterance",
    user_role="seeker",
    assistant_role="supporter",
    utterance_fallback_key="text",
)

SHAREGPT_SPEC = ConversationSpec(
    turns_keys=("conversations",),
    speaker_key="from",
    utterance_key="value",
    user_role="human",
    assistant_role="gpt",
)


def _scan_turns(turns: list[dict[str, Any]], spec: ConversationSpec, meta: ChatMLMeta) -> list[dict[str, str]] | None:
    """Map raw turns to ChatML messages; None when the conversation is unusable."""
    messages = meta.with_system([])
    for turn in turns:
        speaker = str(turn.get(spec.speaker_key, "")).strip().casefold()
        raw_utterance = turn.get(spec.utterance_key)
        if spec.utterance_fallback_key and not raw_utterance:
            raw_utterance = turn.get(spec.utterance_fallback_key)
        utterance = (raw_utterance or "").strip()
        if not utterance:
            continue
        role = spec.role_map.get(speaker)
        if role is None:
            return None
        messages.append({"role": role, "content": utterance})
    if not {"user", "assistant"}.issubset(m["role"] for m in messages):
        return None
    return messages


def csv_to_chatml(
    csv_path: Path,
    user_column: str,
    assistant_column: str,
    *,
    meta: ChatMLMeta,
) -> list[dict[str, Any]]:
    """Convert a CSV file to ChatML-formatted records.

    Args:
        csv_path: Path to the CSV file.
        user_column: Column name for user/seeker utterance.
        assistant_column: Column name for assistant/therapist utterance.
        meta: Record metadata (source, task type, tags, system prompt).

    Returns:
        List of ChatML-formatted dictionaries.
    """
    records: list[dict[str, Any]] = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            user_content = (row.get(user_column) or "").strip()
            assistant_content = (row.get(assistant_column) or "").strip()
            if not user_content or not assistant_content:
                continue
            messages = meta.with_system(
                [
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ]
            )
            records.append(meta.build_record(messages))
    return records


def _conversations_to_chatml(
    conversations: list[dict[str, Any]], spec: ConversationSpec, meta: ChatMLMeta
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for conv in conversations:
        turns: list[dict[str, Any]] = next(
            (conv[key] for key in spec.turns_keys if conv.get(key)),
            [],
        )
        if not turns:
            continue
        messages = _scan_turns(turns, spec, meta)
        if messages is not None:
            records.append(meta.build_record(messages))
    return records


def json_conversation_to_chatml(
    conversations: list[dict[str, Any]],
    *,
    spec: ConversationSpec,
    meta: ChatMLMeta,
) -> list[dict[str, Any]]:
    """Convert JSON conversation turns to ChatML records.

    Args:
        conversations: List of conversation dicts, each containing a list of turns.
        spec: Turn location and speaker-mapping rules.
        meta: Record metadata (source, task type, tags, system prompt).

    Returns:
        List of ChatML records.
    """
    return _conversations_to_chatml(conversations, spec, meta)


def sharegpt_to_chatml(
    conversations: list[dict[str, Any]],
    *,
    spec: ConversationSpec,
    meta: ChatMLMeta,
) -> list[dict[str, Any]]:
    """Convert ShareGPT-format conversations to ChatML records.

    Args:
        conversations: List of ShareGPT-format conversation dicts.
        spec: Turn location and speaker-mapping rules.
        meta: Record metadata (source, task type, tags, system prompt).

    Returns:
        List of ChatML records.
    """
    return _conversations_to_chatml(conversations, spec, meta)


def save_jsonl(records: list[dict[str, Any]], output_path: Path) -> int:
    """Save records as JSONL. Returns count of records written."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    return len(records)
