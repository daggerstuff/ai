#!/usr/bin/env python3
"""Parse Whisper transcripts into speaker-separated OpenAI chat format.

Heuristic approach:
1. Detect and skip TV intro/outro narration.
2. Score each segment for therapist-likelihood.
3. Merge consecutive same-role segments into turns.
4. Output OpenAI chat format with system/assistant/user roles.
"""

import glob
import json
import os
import re
from pathlib import Path
from typing import Any

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_DATA_DIR = _PROJECT_ROOT / "data" / "youtube_mp3s"

IN_DIR = str(_DATA_DIR / "transcripts")
OUT_DIR = str(_DATA_DIR / "dialogues")
MERGED_OUT = str(_DATA_DIR / "phase2_media_training.jsonl")

# Role-assignment scoring thresholds
SHORT_CONVERSATION_TURNS = 12
THERAPIST_SCORE_THRESHOLD = 0.12
MIN_MESSAGES_FOR_OUTPUT = 3

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)


def therapist_score(text: str) -> float:
    t = text.strip().lower()
    if not t:
        return 0.0
    s = 0.0

    for pat in [
        r"^so\b",
        r"^why\b",
        r"^what\b",
        r"^where\b",
        r"^how\b",
        r"^did\b",
        r"^do\b",
        r"^tell\b",
        r"^when\b",
        r"^who\b",
        r"^let\'s\b",
        r"^let\b",
        r"^would\b",
        r"^could\b",
        r"^have\b",
        r"^are\b",
        r"^is\b",
        r"^was\b",
        r"^were\b",
        r"^can\b",
        r"^well,?\b",
        r"^that'?s\b",
        r"^you\b",
        r"^we\b",
    ]:
        if re.search(pat, t):
            s += 0.35

    if "?" in text:
        s += 0.25

    for w in [
        "experience",
        "therapy",
        "therapeutic",
        "session",
        "feelings",
        "emotion",
        "understand",
        "understanding",
        "awareness",
        "recognize",
        "pattern",
        "dynamic",
        "behavior",
        "unconscious",
        "conscious",
        "vulnerable",
        "vulnerability",
        "pain",
        "trauma",
        "relationship",
        "attachment",
        "boundary",
        "boundaries",
        "perspective",
        "reflect",
        "childhood",
        "family",
        "parent",
        "anxiety",
        "depression",
        "shame",
        "guilt",
        "heal",
        "healing",
        "validate",
        "empath",
        "insight",
        "realize",
        "connection",
        "connected",
        "disconnected",
        "comfortable",
        "uncomfortable",
        "honest",
        "authentic",
    ]:
        if w in t:
            s += 0.06

    if re.search(
        r"^(so you|so it|so that|what i hear|what i\'m hearing|it sounds like|i hear that|i understand that)", t
    ):
        s += 0.4

    # Penalties
    if len(t) < SHORT_CONVERSATION_TURNS and "?" not in text:
        s -= 0.4
    if re.search(r"\b(i'm|i am|i don|i can|i have|i was|i think|i feel|i want|i need)\b", t):
        s -= 0.12
    if re.search(
        r"^(yeah|yes|no|nah|nope|mm\b|hmm\b|uh\b|uhhuh|okay|ok\b|right|sure|true|exactly|definitely|absolutely|totally|literally|like,|um,)",
        t,
    ):
        s -= 0.55

    return s


def is_intro_segment(text: str) -> bool:
    t = text.strip().lower()
    return any(
        m in t
        for m in [
            "my name is dr. siri",
            "my name is dr.siri",
            "this week i'm sitting down with",
            "sitting down with",
            "but today he is pushing",
            "but today she is pushing",
            "he's cozart",
            "also known as rapper",
            "17 year old rapper",
            "was arrested for",
            "sentenced to",
            "pointed a gun",
            "possession of marijuana",
            "watch more",
            "subscribe to",
            "follow us",
            "next time on",
            "this episode",
            "remember to",
            "check out our",
            "i'm jay shetty",
            "this podcast",
            "on this episode",
            "today on the podcast",
            "welcome to the",
        ]
    )


def _resolve_show_metadata(fname: str) -> tuple[str, str] | None:
    if "Couples Therapy" in fname:
        return "couples", "Dr. Orna Guralnik"
    if "The Therapist" in fname:
        return "therapist", "Dr. Siri Sat Nam Singh"
    return None


def _detect_intro_range(segments: list[dict[str, Any]], show_type: str) -> tuple[int | None, int | None]:
    if show_type != "therapist":
        return None, None
    intro_start = None
    intro_end = None
    for i, seg in enumerate(segments):
        if is_intro_segment(seg["text"]):
            if intro_start is None:
                intro_start = i
            intro_end = i + 1
    if intro_start is not None and intro_end is None:
        intro_end = intro_start + 10
    return intro_start, intro_end


def _score_segments(
    segments: list[dict[str, Any]],
    intro_start: int | None,
    intro_end: int | None,
) -> list[dict[str, Any]]:
    scored = []
    for i, seg in enumerate(segments):
        if intro_start is not None and intro_end is not None and intro_start <= i < intro_end:
            continue
        text = seg["text"].strip()
        if not text:
            continue
        score = therapist_score(text)
        tl = text.lower()
        if "dr. orna" in tl or "dr orna" in tl or "dr. siri" in tl or "dr siri" in tl:
            score = 10.0
        if is_intro_segment(text):
            score = -10.0
        scored.append({"start": seg["start"], "text": text, "score": score})
    return scored


def _assign_smoothed_roles(scored: list[dict[str, Any]]) -> list[str]:
    roles = ["therapist" if s["score"] > THERAPIST_SCORE_THRESHOLD else "client" for s in scored]
    for i in range(1, len(roles) - 1):
        prev_r = roles[i - 1]
        next_r = roles[i + 1]
        if roles[i] not in (prev_r, next_r) and prev_r == next_r and abs(scored[i]["score"]) <= 1.0:
            roles[i] = prev_r
    return roles


def _merge_dialogue_turns(
    scored: list[dict[str, Any]],
    roles: list[str],
    therapist_name: str,
) -> tuple[list[dict[str, str]], int, int]:
    messages = [{"role": "system", "content": f"You are {therapist_name}. This is a therapy session."}]
    current_role = None
    current_text = ""

    for item, role in zip(scored, roles, strict=True):
        if role == "skip":
            continue
        if role == current_role:
            current_text += " " + item["text"]
            continue
        if current_role is not None:
            oai_role = "assistant" if current_role == "therapist" else "user"
            messages.append({"role": oai_role, "content": current_text.strip()})
        current_role = role
        current_text = item["text"]

    if current_role is not None:
        oai_role = "assistant" if current_role == "therapist" else "user"
        messages.append({"role": oai_role, "content": current_text.strip()})

    therapist_turns = sum(1 for m in messages if m["role"] == "assistant")
    client_turns = sum(1 for m in messages if m["role"] == "user")
    return messages, therapist_turns, client_turns


def extract_dialogue(filepath: str):
    with open(filepath) as f:
        data = json.load(f)

    segments = data.get("segments", [])
    show_meta = _resolve_show_metadata(Path(filepath).name)
    if show_meta is None or not segments:
        return None, None, None

    show_type, therapist_name = show_meta
    intro_start, intro_end = _detect_intro_range(segments, show_type)
    scored = _score_segments(segments, intro_start, intro_end)
    if not scored:
        return None, None, None

    roles = _assign_smoothed_roles(scored)
    messages, therapist_turns, client_turns = _merge_dialogue_turns(scored, roles, therapist_name)
    if len(messages) < MIN_MESSAGES_FOR_OUTPUT:
        return None, None, None

    return messages, therapist_turns, client_turns


def main():
    files = sorted(glob.glob(f"{IN_DIR}/*.json"))
    all_records = []
    stats = []

    for fp in files:
        fname = Path(fp).name
        messages, t_turns, c_turns = extract_dialogue(fp)
        if messages is None or t_turns is None or c_turns is None:
            stats.append({"file": fname, "status": "failed"})
            continue

        dialogue_turns = t_turns + c_turns
        out_path = os.path.join(OUT_DIR, fname.replace(".json", "_dialogue.json"))
        with open(out_path, "w") as f:
            json.dump(
                {
                    "source_file": fname,
                    "messages": messages,
                    "stats": {
                        "therapist_turns": t_turns,
                        "client_turns": c_turns,
                        "total_turns": dialogue_turns,
                    },
                },
                f,
                indent=2,
            )

        all_records.append({"source_file": fname, "messages": messages})
        stats.append(
            {
                "file": fname,
                "status": "ok",
                "therapist_turns": t_turns,
                "client_turns": c_turns,
                "total_turns": dialogue_turns,
            }
        )

    with open(MERGED_OUT, "w") as f:
        f.writelines(json.dumps(rec) + "\n" for rec in all_records)

    ok_count = sum(1 for s in stats if s["status"] == "ok")
    fail_count = sum(1 for s in stats if s["status"] == "failed")
    total_t = sum(s.get("therapist_turns", 0) for s in stats if s["status"] == "ok")
    total_c = sum(s.get("client_turns", 0) for s in stats if s["status"] == "ok")
    total = sum(s.get("total_turns", 0) for s in stats if s["status"] == "ok")

    stats_path = MERGED_OUT.replace(".jsonl", "_stats.json")
    with open(stats_path, "w") as f:
        json.dump(
            {
                "total_files": len(files),
                "success": ok_count,
                "failed": fail_count,
                "total_therapist_turns": total_t,
                "total_client_turns": total_c,
                "total_dialogue_turns": total,
                "per_file": stats,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
