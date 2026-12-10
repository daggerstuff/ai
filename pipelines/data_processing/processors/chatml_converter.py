from __future__ import annotations

from typing import Any


class ChatMLConverter:
    """Normalizes various extracted formats into strict ChatML."""

    def __init__(self) -> None:
        self.default_system_prompt = (
            "You are Pixel, a highly empathetic and clinically precise AI "
            "therapist. You balance deep psychological insight with a warm, "
            "authentic conversational style."
        )

    @staticmethod
    def _normalize_role(role: str, include_gpt: bool = False) -> str | None:
        if role in {"client", "user", "human"}:
            return "user"
        assistant_roles = (
            {"therapist", "assistant", "ai", "system", "gpt"}
            if include_gpt
            else {
                "therapist",
                "assistant",
                "ai",
                "system",
            }
        )
        if role in assistant_roles:
            return None if role == "system" else "assistant"
        return "user"

    def _convert_voice_training(self, raw: dict[str, Any]) -> list[dict[str, Any]]:
        conv = raw.get("conversation", []) or raw.get("messages", [])
        out: list[dict[str, Any]] = []
        for turn in conv:
            role = self._normalize_role(turn.get("role", "user"))
            if role is None:
                continue
            out.append({"role": role, "content": turn.get("content", "")})
        return out

    @staticmethod
    def _convert_psychology_knowledge(raw: dict[str, Any], metadata: dict[str, Any]) -> list[dict[str, Any]]:
        text = raw.get("text", "")
        book_name = metadata.get("book_name", "Clinical Text")
        return [
            {
                "role": "user",
                "content": f"Please process and store this clinical knowledge from {book_name}:\n\n{text}",
            },
            {
                "role": "assistant",
                "content": "I have integrated this clinical knowledge and will apply it in therapeutic contexts.",
            },
        ]

    @staticmethod
    def _convert_reasoning(raw: dict[str, Any]) -> list[dict[str, Any]]:
        if "Context" in raw and "Response" in raw:
            return [
                {"role": "user", "content": raw["Context"]},
                {"role": "assistant", "content": raw["Response"]},
            ]
        if "text" in raw and isinstance(raw["text"], list):
            return [{"role": turn.get("role", "user"), "content": turn.get("content", "")} for turn in raw["text"]]
        return [
            {"role": "user", "content": str(raw)},
            {"role": "assistant", "content": "Acknowledged."},
        ]

    def _convert_fallback(self, raw: dict[str, Any]) -> list[dict[str, Any]]:
        if "Context" in raw and "Response" in raw:
            return [
                {"role": "user", "content": str(raw["Context"])},
                {"role": "assistant", "content": str(raw["Response"])},
            ]
        if "instruction" in raw and "output" in raw:
            user_msg = raw["instruction"]
            if raw.get("input"):
                user_msg += "\n" + raw["input"]
            return [
                {"role": "user", "content": str(user_msg)},
                {"role": "assistant", "content": str(raw["output"])},
            ]
        if "messages" in raw or "conversation" in raw or ("text" in raw and isinstance(raw["text"], list)):
            conv = (
                raw.get("messages", [])
                or raw.get("conversation", [])
                or (raw.get("text", []) if isinstance(raw.get("text"), list) else [])
            )
            out: list[dict[str, Any]] = []
            for turn in conv:
                role = self._normalize_role(turn.get("role", turn.get("from", "user")), include_gpt=True)
                if role is None:
                    continue
                content = turn.get("content", turn.get("value", ""))
                out.append({"role": role, "content": str(content)})
            return out
        return [
            {"role": "user", "content": str(raw)},
            {"role": "assistant", "content": "Acknowledged."},
        ]

    def convert(self, extracted_record: dict[str, Any]) -> dict[str, Any]:
        """
        Takes an extracted record containing 'raw_data' and 'metadata',
        and returns a standard ChatML dict.
        """
        metadata = extracted_record.get("metadata", {})
        source_family = metadata.get("source_family", "unknown")
        raw = extracted_record.get("raw_data", {})

        messages = [{"role": "system", "content": self.default_system_prompt}]
        if source_family == "voice_training":
            messages.extend(self._convert_voice_training(raw))
        elif source_family == "psychology_knowledge":
            messages.extend(self._convert_psychology_knowledge(raw, metadata))
        elif source_family == "reasoning_enhancement":
            messages.extend(self._convert_reasoning(raw))
        else:
            messages.extend(self._convert_fallback(raw))

        return {"messages": messages, "metadata": metadata}
