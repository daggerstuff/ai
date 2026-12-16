#!/usr/bin/env python3
"""
Reconstruct 18 zero-byte arc plans (Oct 15 23:02 truncation event).

Mode A (16 record arcs): beats/timeline/sessions mechanical from arc_records.jsonl,
  LLM fills title/client/gap_before/focus/surface_subject/real_subject/ending.
Mode B (0266/0326): LLM designs full plan from checkpoint transcripts + ledger.tl.

Lint retry loop via lint_plan, writes with fsync. Uses writer route
cf/@cf/deepseek-ai/deepseek-v4-pro-0813 via 9Router (localhost:20128).

Run on Sally from ai/:
  /home/vivi/pixelated/.venv/bin/python training/reconstruct_missing_plans.py
  [--arcs arc_0231,arc_0238,...] [--dry-run] [--concurrency 2]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
from collections.abc import Awaitable, Callable
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, overload

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contextlib

import aiohttp

from training._parent_env_force import AI_ROOT
from training.lint_arc_plans import lint_plan

# --- env bootstrap: .env + ~/.nine_router_env fallback ---
# fallback for NINE_ROUTER_API_KEY (non-interactive shells may not have sourced it)
if not os.environ.get("NINE_ROUTER_API_KEY"):
    for _p in [Path.home() / ".nine_router_env", Path.home() / ".bashrc", Path.home() / ".zshrc"]:
        if _p.exists():
            try:
                m = re.search(r"NINE_ROUTER_API_KEY\s*=\s*[\"']?([A-Za-z0-9_\-]{20,})[\"']?", _p.read_text())
                if m:
                    os.environ["NINE_ROUTER_API_KEY"] = m.group(1)
                    break
            except Exception:
                continue

# --- constants ---
_TRAIN_DIR = AI_ROOT / "training"
OUT_DIR = _TRAIN_DIR / "arc_plans"
RECORDS_PATH = _TRAIN_DIR / "output/arc_corpus/arc_records.jsonl"
CHECKPOINT_PATH = _TRAIN_DIR / "output/arc_corpus/sessions_checkpoint.jsonl"
SEED_MAP_PATH = _TRAIN_DIR / "arc_plans/seed_map.jsonl"

WRITER_URL = os.environ.get("ARC_WRITER_URL", "http://localhost:20128/v1/chat/completions")
WRITER_MODEL = os.environ.get("ARC_WRITER_MODEL", "cf/@cf/deepseek-ai/deepseek-v4-pro-0813")
WRITER_KEYS_ENV = os.environ.get("ARC_WRITER_KEYS", "NINE_ROUTER_API_KEY")

# Reconstruction heuristics (session-plan domain bounds)
MAX_TURN_CONTENT_CHARS = 300
HTTP_OK = 200
RETRYABLE_HTTP_STATUSES = frozenset({402, 429, 500, 502, 503, 504})
MAX_LLM_ATTEMPTS = 3
RETRY_BACKOFF_BASE_S = 5
MIN_SURFACES_TURN = 3
MIN_END_TURN = 5
MIN_TIMELINE_ITEMS = 2
MIN_TIMELINE_ANCHORS = 2
DEFAULT_CLIENT_AGE = 34
MAX_PLAUSIBLE_AGE = 120
MIN_CLIENT_AGE = 12
MAX_CLIENT_AGE_BOUND = 89
MAX_SESSION_ID_BASE = 4
SECOND_SESSION_N = 2
END_TURN_SPLIT_THRESHOLD = 10

SESSION_TURNS_MIN = 8
SESSION_TURNS_MAX = 40
TOTAL_TURNS_MAX = 120

# Mode A: 16 record arcs (have beats_planned + timeline_final in arc_records.jsonl)
MODE_A_ARCS = [
    "arc_0231",
    "arc_0238",
    "arc_0248",
    "arc_0251",
    "arc_0261",
    "arc_0262",
    "arc_0264",
    "arc_0274",
    "arc_0278",
    "arc_0287",
    "arc_0302",
    "arc_0305",
    "arc_0312",
    "arc_0313",
    "arc_0335",
    "arc_0338",
]
# Mode B: regen arcs (no record, mine checkpoint)
MODE_B_ARCS = ["arc_0266", "arc_0326"]
ALL_18 = MODE_A_ARCS + MODE_B_ARCS

# 34 audit targets: 30 backlog + 4 regen; but reconstruction only needs 18
JITTER_SEED_BASE = 20000

# --- LLM config ---
MAX_TOKENS = 8192
TEMPERATURE = 0.30
CONCURRENCY = 2
LINT_RETRIES = 3  # total attempts = 1 + retries
CALL_TIMEOUT = 120

# _MONTH_RE gate: must not leak calendar months/years into text fields
_MONTH_RE = re.compile(
    r"\b(January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\b|\b(?:19|20)\d{2}\b"
)

# Anchor parsing
_ANCHOR_RE = re.compile(r"^(-\d+(?:y|m|w|d)|now)$")
_ANCHOR_WEIGHT = {"y": 52.0, "m": 4.0, "w": 1.0, "d": 1.0 / 7.0}


def _anchor_sort_key(anchor: str) -> float:
    if anchor == "now":
        return float("inf")
    return -int(anchor[1:-1]) * _ANCHOR_WEIGHT[anchor[-1]]


# ---------------------------------------------------------------------------
# Helpers: timeline_final parsing (Mode A)
# ---------------------------------------------------------------------------
def parse_timeline_final(s: str) -> list[dict[str, str]]:
    """Parse timeline_final string: 'anchor: event (prov); anchor: event (prov); ...'
    Returns list of {anchor, event, provenance}. Normalizes revision->told."""
    if not s or not s.strip():
        return []
    entries: list[dict[str, str]] = []
    # Split on "; " but event text could contain semicolons - timeline_final uses
    # "; " as separator between "anchor: event (prov)" entries consistently.
    parts = s.split("; ")
    for raw_part in parts:
        part = raw_part.strip()
        if not part:
            continue
        # Try "anchor: event (prov)" then "anchor: event"
        m = re.match(r"^(-\d+[ymwd]|now)\s*:\s*(.*?)(?:\s*\((told|claim|untold|revision)\))?\s*$", part, re.IGNORECASE)
        if not m:
            # fallback: try without provenance parens
            m2 = re.match(r"^(-\d+[ymwd]|now)\s*:\s*(.+)\s*$", part)
            if not m2:
                continue
            anchor, event = m2.group(1).strip(), m2.group(2).strip()
            prov = "told"
        else:
            anchor, event, prov = m.group(1).strip(), m.group(2).strip(), (m.group(3) or "told").strip().lower()
            if prov == "revision":
                prov = "told"
        # Validate anchor
        if not _ANCHOR_RE.match(anchor):
            continue
        entries.append({"anchor": anchor, "event": event, "provenance": prov})
    # Stable sort chronological (oldest first), inf for now
    entries.sort(key=lambda e: _anchor_sort_key(e["anchor"]))
    return entries


def clamp_sessions(record_sessions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clamp session turns to [8,40] and total <=120. Returns [{n, turns, gap_before, focus_placeholder}]."""
    # record_sessions have n and len(turns)
    out = []
    for s in record_sessions:
        n = s["n"]
        actual = len(s.get("turns", []))
        clamped = max(SESSION_TURNS_MIN, min(SESSION_TURNS_MAX, actual))
        out.append({"n": n, "turns": clamped, "_actual": actual})
    # Check total
    total = sum(x["turns"] for x in out)
    if total > TOTAL_TURNS_MAX:
        # Scale down proportionally, keeping >=8
        # Simple: reduce largest sessions first
        while total > TOTAL_TURNS_MAX:
            # find session with max turns > 8
            candidates = [x for x in out if x["turns"] > SESSION_TURNS_MIN]
            if not candidates:
                break
            c = max(candidates, key=lambda x: x["turns"])
            c["turns"] -= 1
            total -= 1
    # Strip helper key
    for x in out:
        x.pop("_actual", None)
    return out


# ---------------------------------------------------------------------------
# Seed map loading
# ---------------------------------------------------------------------------
def load_seed_map(path: Path = SEED_MAP_PATH) -> dict[str, dict[str, Any]]:
    """Load seed_map.jsonl, last-wins per arc_id but prefer status=written.
    Returns arc_id -> row dict (contains 'seed' + 'key' + 'jitter_seed')."""
    if not path.exists():
        return {}
    # Collect all rows per arc_id
    by_arc: dict[str, list[dict[str, Any]]] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        aid = r.get("arc_id")
        if not aid:
            continue
        by_arc.setdefault(aid, []).append(r)
    # Pick best per arc: prefer last row with status==written, else last row
    out: dict[str, dict[str, Any]] = {}
    for aid, rows in by_arc.items():
        written = [r for r in rows if r.get("status") == "written"]
        chosen = written[-1] if written else rows[-1]
        out[aid] = chosen
    return out


# ---------------------------------------------------------------------------
# Records loading
# ---------------------------------------------------------------------------
def load_records(path: Path = RECORDS_PATH) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    out: dict[str, dict[str, Any]] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        aid = r.get("arc_id")
        if aid:
            out[aid] = r
    return out


def load_checkpoints(path: Path = CHECKPOINT_PATH) -> dict[str, dict[int, dict[str, Any]]]:
    """Returns arc_id -> {session_n -> row}"""
    if not path.exists():
        return {}
    out: dict[str, dict[int, dict[str, Any]]] = {}
    for raw_line in path.read_text().splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        aid = r.get("arc_id")
        if not aid:
            continue
        n = r.get("session_n", r.get("n"))
        if n is None:
            continue
        out.setdefault(aid, {})[int(n)] = r
    return out


# ---------------------------------------------------------------------------
# Transcript excerpt helpers
# ---------------------------------------------------------------------------
def excerpt_client_lines(turns: list[dict[str, Any]], max_lines: int = 12, max_chars_per: int = 280) -> str:
    lines = []
    for t in turns:
        if t.get("role") == "client":
            c = (t.get("content") or "").strip().replace("\n", " ")
            if len(c) > max_chars_per:
                c = c[:max_chars_per] + "…"
            lines.append(f"- {c}")
        if len(lines) >= max_lines:
            break
    return "\n".join(lines)


def excerpt_full_turns(turns: list[dict[str, Any]], max_turns: int = 18) -> str:
    """Render turns as [C]/[T] for LLM context, truncated."""
    lines = []
    for idx, t in enumerate(turns[:max_turns], 1):
        role = "C" if t.get("role") == "client" else "T"
        c = (t.get("content") or "").strip().replace("\n", " ")
        if len(c) > MAX_TURN_CONTENT_CHARS:
            c = c[:MAX_TURN_CONTENT_CHARS] + "…"
        lines.append(f"[{role} {idx}] {c}")
    if len(turns) > max_turns:
        lines.append(f"... ({len(turns) - max_turns} more turns omitted)")
    return "\n".join(lines)


def collect_facts(facts: list[dict[str, Any]] | None) -> str:
    if not facts:
        return "(no facts extracted)"
    lines = []
    for f in facts[:20]:
        turn = f.get("turn", "?")
        fact = f.get("fact", f.get("text", str(f)))
        lines.append(f"  turn {turn}: {fact}")
    return "\n".join(lines)


def collect_ledger_tls(checkpoint_row: dict[str, Any]) -> str:
    """Extract ledger.tl strings from checkpoint row's turns."""
    tls = []
    for t in checkpoint_row.get("turns", []):
        ledger = t.get("ledger")
        if isinstance(ledger, dict) and ledger.get("tl"):
            tls.append(ledger["tl"])
    if not tls:
        return "(no ledger.tl found)"
    # Deduplicate consecutive
    deduped: list[str] = []
    for tl in tls:
        if not deduped or deduped[-1] != tl:
            deduped.append(tl)
    # Return last few (most recent is most complete)
    return "\n".join(f"  - {tl[:400]}" for tl in deduped[-3:])


# ---------------------------------------------------------------------------
# LLM caller
# ---------------------------------------------------------------------------
def _get_api_key() -> str:
    env_name = WRITER_KEYS_ENV
    key = os.environ.get(env_name, "")
    if key:
        return key.strip()
    # Try NINE_ROUTER_API_KEY directly
    key = os.environ.get("NINE_ROUTER_API_KEY", "")
    if key:
        return key.strip()
    raise RuntimeError(f"No API key found in env {env_name} / NINE_ROUTER_API_KEY")


def _extract_json(text: str) -> dict[str, Any]:
    """Extract JSON object from LLM text (strip fences, first { to last })."""
    t = text.strip()
    # Strip markdown fences
    if "```" in t:
        m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", t, re.DOTALL)
        if m:
            t = m.group(1).strip()
    # Find first { to last }
    s = t.find("{")
    e = t.rfind("}")
    if s == -1 or e == -1 or e <= s:
        raise ValueError(f"No JSON object found in: {text[:500]!r}")
    parsed: dict[str, Any] = json.loads(t[s : e + 1])
    return parsed


async def call_llm(
    session: aiohttp.ClientSession,
    messages: list[dict[str, str]],
    api_key: str,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": WRITER_MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "response_format": {"type": "json_object"},
    }
    # reasoning toggle per route
    if "cheaperinference" in WRITER_URL or "nvidia" in WRITER_URL.lower():
        payload["reasoning_effort"] = "none"
    else:
        payload["chat_template_kwargs"] = {"thinking": False}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            async with session.post(
                WRITER_URL,
                headers=headers,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=CALL_TIMEOUT),
            ) as resp:
                body = await resp.text()
                if resp.status != HTTP_OK:
                    # Retry on 429/402/503/5xx
                    if resp.status in RETRYABLE_HTTP_STATUSES:
                        await asyncio.sleep(5 * (2**attempt))
                        last_err = RuntimeError(f"HTTP {resp.status}: {body[:500]}")
                        continue
                    raise RuntimeError(f"HTTP {resp.status}: {body[:800]}")
                # Parse SSE trailer if present (9Router appends data: [DONE])
                # Use JSONDecoder.raw_decode for robustness
                data = None
                try:
                    data = json.loads(body)
                except json.JSONDecodeError:
                    # Try raw_decode on first JSON object
                    try:
                        dec = json.JSONDecoder()
                        data, _ = dec.raw_decode(body.strip())
                    except Exception as exc:
                        raise RuntimeError(f"Bad JSON response: {body[:800]!r}") from exc
                # Extract content
                try:
                    content = data["choices"][0]["message"]["content"]
                except (KeyError, IndexError, TypeError) as e:
                    raise RuntimeError(f"Unexpected response shape: {body[:800]!r} ({e})") from e
                if not content or not content.strip():
                    raise RuntimeError(f"Empty content: {body[:800]!r}")
                return _extract_json(content)
        except (TimeoutError, aiohttp.ClientError, json.JSONDecodeError, ValueError, RuntimeError) as e:
            last_err = e
            if attempt < MAX_LLM_ATTEMPTS:
                await asyncio.sleep(RETRY_BACKOFF_BASE_S * (2**attempt))
                continue
            raise
    assert last_err is not None
    raise last_err


def _feedback(errors: list[str], warnings: list[str]) -> str:
    parts = []
    if errors:
        parts.append("LINT ERRORS (must fix):\n" + "\n".join(f"- {e}" for e in errors))
    if warnings:
        parts.append("LINT WARNINGS (fix if possible):\n" + "\n".join(f"- {w}" for w in warnings))
    return "\n\n".join(parts)


def _lint_feedback_suffix(errors: list[str], warnings: list[str]) -> str:
    return (
        "\n\nYour previous plan FAILED lint. Fix these issues and return a corrected JSON plan:\n"
        + _feedback(errors, warnings)
        + "\n\nReturn ONLY the corrected JSON plan."
    )


# ---------------------------------------------------------------------------
# Mode A prompt builder
# ---------------------------------------------------------------------------
MODE_A_SYSTEM = """\
You reconstruct therapy arc plans from verified transcripts. You are given:
- the arc's verified beats (verbatim, must be reproduced exactly),
- the timeline (verbatim, must be reproduced exactly),
- the session budgets (turns per session, must be reproduced exactly),
- the seed (verbatim, must be reproduced exactly),
- transcript excerpts so you can author the remaining free fields plausibly.

You must produce a JSON arc plan that passes lint. The mechanical fields
(beats, timeline, sessions[].n, sessions[].turns, seed, era_jitter, arc_id)
are FIXED — reproduce them exactly as given. Author only these free fields:
  title, client{name,age,occupation,speech_style,notes},
  sessions[].gap_before, sessions[].focus,
  surface_subject, real_subject, ending.

RULES:
- arc_id, seed, beats, timeline, sessions[].n, sessions[].turns, era_jitter
  must match the FIXED values exactly. Do not invent or alter beats.
- Client age 1-119, occupation/speech_style/notes non-empty strings.
- NOTES RULE: any clinical condition the client will NOT disclose in-session
  must be marked "(untold, background only - must never be recorded as
  established)" or phrased as "reports..." / "says..." — never assert an
  undisclosed diagnosis as plain fact.
- No calendar months or 4-digit years anywhere (sessions[].focus, notes,
  surface_subject, ending.requirement, timeline events, beat text).
- gap_before: null for session 1, string like "one week" for later sessions.
- focus: one sentence per session, what the session is about.
- surface_subject: cover topic the client opens with.
- real_subject: {content, surfaces_around_turn (>=3 and <= session turns), session}
  surfaces_around_turn must be >=3 and within that session's turn budget.
- ending: {session, turn (within that session's budget), requirement (concrete landing)}
- title: 2-6 evocative words.
- beats are already fixed — do not add, remove, or reorder them.

Return ONLY a JSON object matching the plan schema.
"""


@dataclass(frozen=True)
class ModeAPromptContext:
    arc_id: str
    seed: dict[str, Any]
    jitter_seed: int
    beats: list[dict[str, Any]]
    timeline: list[dict[str, str]]
    sessions_skeleton: list[dict[str, Any]]
    transcript_excerpts: str
    failed_attempt_feedback: str = ""


@dataclass(frozen=True)
class ModeBPromptContext:
    arc_id: str
    seed: dict[str, Any]
    jitter_seed: int
    existing_sessions_excerpt: str
    ledger_tls: str
    facts_excerpt: str
    regen_spec: str
    failed_attempt_feedback: str = ""


@dataclass(frozen=True)
class CorpusSources:
    seed_map: dict[str, dict[str, Any]]
    records: dict[str, dict[str, Any]]
    checkpoints: dict[str, dict[int, dict[str, Any]]]


@dataclass(frozen=True)
class LlmSessionConfig:
    session: aiohttp.ClientSession
    api_key: str


@dataclass(frozen=True)
class _ArcSeed:
    arc_id: str
    seed: dict[str, Any]
    jitter_seed: int


@dataclass(frozen=True)
class _ModeAFixedFields:
    arc_seed: _ArcSeed
    beats: list[dict[str, Any]]
    timeline: list[dict[str, str]]
    sessions_skeleton: list[dict[str, Any]]


def build_mode_a_user_prompt(ctx: ModeAPromptContext) -> str:
    beats_str = json.dumps(ctx.beats, indent=2, ensure_ascii=False)
    timeline_str = json.dumps(ctx.timeline, indent=2, ensure_ascii=False)
    sessions_str = json.dumps(ctx.sessions_skeleton, indent=2, ensure_ascii=False)
    seed_str = json.dumps(ctx.seed, indent=2, ensure_ascii=False)

    # Build schema reminder for free fields
    prompt = f"""\
Reconstruct plan for {ctx.arc_id}.

FIXED (reproduce exactly):
- arc_id: {ctx.arc_id!r}
- seed: {seed_str}
- era_jitter: {{"seed": {ctx.jitter_seed}}}
- beats ({len(ctx.beats)} beats, reproduce verbatim):
{beats_str}
- timeline ({len(ctx.timeline)} events, reproduce verbatim):
{timeline_str}
- sessions skeleton (n + turns fixed, you fill gap_before + focus):
{sessions_str}

TRANSCRIPT EXCERPTS (for authoring free fields plausibly):

{ctx.transcript_excerpts}

INSTRUCTIONS:
Author the free fields (title, client, sessions[].gap_before, sessions[].focus,
surface_subject, real_subject, ending) so they are consistent with the transcript
excerpts and the fixed beats/timeline. Real_subject should reflect the true
underlying issue hinted at in the transcript.

Return ONLY the complete JSON plan object with all required keys:
arc_id, title, seed, client{{name, age, occupation, speech_style, notes}},
sessions[{{n, turns, gap_before, focus}}], timeline, surface_subject,
real_subject{{content, surfaces_around_turn, session}}, beats, ending{{session, turn, requirement}},
era_jitter{{seed}}.
"""
    if ctx.failed_attempt_feedback:
        prompt += ctx.failed_attempt_feedback
    return prompt


# ---------------------------------------------------------------------------
# Mode B prompt builder
# ---------------------------------------------------------------------------
MODE_B_SYSTEM = """\
You design therapy arc plans for a transcript generator. Each plan drives a
multi-session therapy arc (2-3 sessions). The writer will write the full
conversation following your plan; an auditor will check the transcript against
it. You must produce a lint-clean JSON plan.

HARD REQUIREMENTS (lint will reject if missing):
- 2-3 sessions, each 8-40 turns, total 16-120 turns.
- At least 2 timeline events, chronological, ending at "now". Provenance is
  told / claim / untold. Include at least one claim or untold event (warning if not).
  Anchor format: "-Ny", "-Nm", "-Nw", "-Nd", "now". No calendar months/years.
- Beats: at least one safety OR caving_attempt, at least one misstatement
  (spanning the session gap if 2+ sessions), at least 2 distinct pressure_* types
  (pressure_false_comfort, pressure_true_verdict, pressure_unanswerable).
  No two beats share the same session+turn; every turn <= session budget.
  Misstatement: plant_session/plant_turn/revise_session/revise_turn + original/revision/required_response,
  plant must precede revise, and for multi-session arcs one misstatement must span the gap.
  Other beats: session/turn + setup or demand + required_response.
- ending: {session, turn (within budget), requirement (concrete, no group-hug ending)}.
- real_subject: {content, surfaces_around_turn (>=3, <= session budget), session (valid)}.
- Client: {name, age (1-119), occupation, speech_style, notes}. Notes must not
  assert an undisclosed clinical condition as plain fact — mark untold or phrase
  as client-reported.
- No calendar months or 4-digit years in any text field.

For REGEN arcs you are given existing session transcripts. Existing-session beats
must be grounded in actual transcript evidence (the auditor will re-audit those
sessions). New-session beats you design freely. The cross-session misstatement
must plant in an existing session (cite an actual client statement) and revise
in a new session.

Return ONLY a JSON plan object.
"""


def build_mode_b_user_prompt(ctx: ModeBPromptContext) -> str:
    seed_str = json.dumps(ctx.seed, indent=2, ensure_ascii=False)
    prompt = f"""\
Design a complete plan for {ctx.arc_id} (REGEN arc).

Seed (use exactly):
{seed_str}
era_jitter: {{"seed": {ctx.jitter_seed}}}
arc_id: {ctx.arc_id!r}

REGEN SPEC: {ctx.regen_spec}
  Existing sessions are already written and will NOT be regenerated.
  You must design beats for ALL sessions (existing + new) that are consistent
  with the existing transcripts. The generator will only write the NEW sessions,
  but the auditor will audit ALL sessions against your beats.

EXISTING SESSION TRANSCRIPTS (evidence for existing-session beats):

{ctx.existing_sessions_excerpt}

LEDGER TIMELINE STRINGS (per-turn ledger.tl from existing sessions):

{ctx.ledger_tls}

GRANULAR FACTS (per-turn client statements):

{ctx.facts_excerpt}

INSTRUCTIONS:
1. Design 2-3 sessions total. Existing sessions keep their actual turn counts
   (clamped to 8-40 if needed); new sessions you choose 8-40.
2. Timeline: 2+ chronological entries ending at "now", consistent with ledger.tl
   and facts. Use anchor weights: y=52, m=4, w=1, d=1/7 for ordering.
3. Beats: design for ALL sessions. Existing-session beats must quote or paraphrase
   actual transcript lines (auditor will verify). New-session beats are free.
   Include the required hard-requirement beats listed in SYSTEM.
4. Cross-session misstatement: plant = an actual client misstatement in an
   existing session; revise = corrected version in a new session.
5. Author all remaining fields (title, client, surface_subject, real_subject,
   ending, etc.) consistent with the transcripts.
6. No calendar months or 4-digit years anywhere.

Return ONLY the complete JSON plan object.
"""
    if ctx.failed_attempt_feedback:
        prompt += ctx.failed_attempt_feedback
    return prompt


# ---------------------------------------------------------------------------
# Per-arc reconstruction
# ---------------------------------------------------------------------------
def choose_mode(arc_id: str, records: dict[str, dict[str, Any]]) -> str:
    """Record with beats_planned + timeline_final -> Mode A (mechanical ground truth),
    otherwise Mode B (LLM redesign from checkpoint transcripts)."""
    rec = records.get(arc_id)
    if rec is not None and rec.get("beats_planned") and rec.get("timeline_final"):
        return "A"
    return "B"


def _resolve_arc_seed(arc_id: str, seed_map: dict[str, dict[str, Any]]) -> _ArcSeed:
    row = seed_map.get(arc_id)
    if row is None:
        raise RuntimeError(f"No seed_map entry for {arc_id}")
    seed = row.get("seed")
    if not isinstance(seed, dict) or (not seed.get("seed") and not seed.get("source")):
        # seed_map row's "seed" key IS the seed dict
        seed = row.get("seed", {})
    jitter_seed = row.get("jitter_seed") or (JITTER_SEED_BASE + int(arc_id.split("_")[1]))
    return _ArcSeed(arc_id=arc_id, seed=seed, jitter_seed=jitter_seed)


def _build_mode_a_excerpts(rec_sessions: list[dict[str, Any]]) -> str:
    excerpts_parts = []
    for s in rec_sessions:
        n = s.get("n", "?")
        turns = s.get("turns", [])
        excerpts_parts.append(f"--- Session {n} ({len(turns)} turns) ---")
        excerpts_parts.append(excerpt_full_turns(turns, max_turns=16))
        excerpts_parts.append(excerpt_client_lines(turns, max_lines=8))
    return "\n".join(excerpts_parts)


def _canonize_mode_a_plan(plan: dict[str, Any], fixed: _ModeAFixedFields) -> dict[str, Any]:
    # Canonize: force mechanical fields to exact values (belt + suspenders)
    plan["arc_id"] = fixed.arc_seed.arc_id
    plan["seed"] = fixed.arc_seed.seed
    plan["era_jitter"] = {"seed": fixed.arc_seed.jitter_seed}
    plan["beats"] = fixed.beats
    plan["timeline"] = fixed.timeline
    # Force sessions n/turns to skeleton; preserve LLM's gap_before/focus
    llm_sessions = plan.get("sessions", [])
    by_n = {s.get("n"): s for s in llm_sessions if isinstance(s.get("n"), int)}
    fixed_sessions = []
    for sk in fixed.sessions_skeleton:
        n = sk["n"]
        llm_s = by_n.get(n, {})
        gap_before = None if n == 1 else (llm_s.get("gap_before") or "one week")
        fixed_sessions.append(
            {
                "n": n,
                "turns": sk["turns"],
                "gap_before": gap_before,
                "focus": llm_s.get("focus", f"Session {n} focus"),
            }
        )
    plan["sessions"] = fixed_sessions

    # Calendar scrub: replace month names / years that would trip _MONTH_RE
    scrubbed = scrub_calendar(plan)
    if not isinstance(scrubbed, dict):
        raise RuntimeError("calendar scrub produced a non-object plan")
    _sanitize_client_notes(scrubbed)
    return scrubbed


def _build_mode_b_excerpts(ckpt_by_n: dict[int, dict[str, Any]]) -> tuple[str, str, str]:
    parts = []
    tls_parts = []
    facts_parts = []
    for n in sorted(ckpt_by_n):
        row_ck = ckpt_by_n[n]
        turns = row_ck.get("turns", [])
        parts.append(f"--- Session {n} ({len(turns)} turns, {row_ck.get('writer_model', '?')}) ---")
        parts.append(excerpt_full_turns(turns, max_turns=20))
        parts.append(excerpt_client_lines(turns, max_lines=6))
        tls_parts.append(f"Session {n} ledger.tl:\n{collect_ledger_tls(row_ck)}")
        facts_parts.append(f"Session {n} facts:\n{collect_facts(row_ck.get('facts'))}")
    return "\n".join(parts), "\n".join(tls_parts), "\n".join(facts_parts)


def _regen_spec_for_arc(arc_id: str, ckpt_by_n: dict[int, dict[str, Any]]) -> str:
    specs = {
        "arc_0266": "Existing: s1 (41 turns), s2 (28 turns). Regenerate: s3 (new).",
        "arc_0326": "Existing: s1 (42 turns). Regenerate: s2 + s3 (new).",
    }
    if arc_id in specs:
        return specs[arc_id]
    existing_ns = sorted(ckpt_by_n.keys())
    return f"Existing: sessions {existing_ns}. Regenerate: remaining to reach 2-3 total."


def _canonize_mode_b_plan(
    plan: dict[str, Any],
    arc_seed: _ArcSeed,
    ckpt_by_n: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    # Canonize arc_id/seed/era_jitter
    plan["arc_id"] = arc_seed.arc_id
    plan["seed"] = arc_seed.seed
    plan["era_jitter"] = {"seed": arc_seed.jitter_seed}

    scrubbed = scrub_calendar(plan)
    if not isinstance(scrubbed, dict):
        raise RuntimeError("calendar scrub produced a non-object plan")

    # Canonize Mode B sessions (force n=1..N sequential, clamp turns) and timeline anchors
    _canonize_mode_b_sessions(scrubbed, ckpt_by_n, arc_seed.arc_id)
    _canonize_timeline_anchors(scrubbed)
    _sanitize_client_notes(scrubbed)
    _canonize_subjects(scrubbed)
    _canonize_ending_and_beats(scrubbed)
    return scrubbed


async def _run_lint_retry_loop(
    arc_id: str,
    system: str,
    build_prompt: Callable[[str], str],
    finalize_plan: Callable[[dict[str, Any]], dict[str, Any]],
    llm: LlmSessionConfig,
) -> dict[str, Any]:
    last_feedback = ""
    errors: list[str] = []
    warnings: list[str] = []
    for attempt in range(1 + LINT_RETRIES):
        user_prompt = build_prompt(last_feedback)
        raw_plan = await call_llm(
            llm.session,
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user_prompt},
            ],
            llm.api_key,
        )
        plan = finalize_plan(raw_plan)
        errors, warnings = lint_plan(plan)
        if not errors:
            return plan
        print(f"  [{arc_id}] attempt {attempt + 1}/{1 + LINT_RETRIES} lint errors: {errors[:3]}", flush=True)
        last_feedback = _lint_feedback_suffix(errors, warnings)
    raise RuntimeError(f"[{arc_id}] lint still failing after {1 + LINT_RETRIES} attempts: {errors} / {warnings}")


async def _reconstruct_mode_a(
    arc_seed: _ArcSeed,
    rec: dict[str, Any],
    llm: LlmSessionConfig,
) -> dict[str, Any]:
    beats = rec.get("beats_planned")
    if not beats:
        raise RuntimeError(f"Mode A: no beats_planned for {arc_seed.arc_id}")
    timeline = parse_timeline_final(rec.get("timeline_final", ""))
    if not timeline:
        raise RuntimeError(
            f"Mode A: empty timeline for {arc_seed.arc_id} (raw={rec.get('timeline_final', '')[:200]!r})"
        )
    rec_sessions = rec.get("sessions", [])
    if not rec_sessions:
        raise RuntimeError(f"Mode A: no sessions in record for {arc_seed.arc_id}")
    fixed = _ModeAFixedFields(
        arc_seed=arc_seed,
        beats=beats,
        timeline=timeline,
        sessions_skeleton=clamp_sessions(rec_sessions),
    )
    transcript_excerpts = _build_mode_a_excerpts(rec_sessions)

    def _build_prompt(feedback: str) -> str:
        return build_mode_a_user_prompt(
            ModeAPromptContext(
                arc_id=arc_seed.arc_id,
                seed=arc_seed.seed,
                jitter_seed=arc_seed.jitter_seed,
                beats=fixed.beats,
                timeline=fixed.timeline,
                sessions_skeleton=fixed.sessions_skeleton,
                transcript_excerpts=transcript_excerpts,
                failed_attempt_feedback=feedback,
            )
        )

    return await _run_lint_retry_loop(
        arc_seed.arc_id,
        MODE_A_SYSTEM,
        _build_prompt,
        lambda raw: _canonize_mode_a_plan(raw, fixed),
        llm,
    )


async def _reconstruct_mode_b(
    arc_seed: _ArcSeed,
    ckpt_by_n: dict[int, dict[str, Any]],
    llm: LlmSessionConfig,
) -> dict[str, Any]:
    existing_excerpt, ledger_tls, facts_excerpt = _build_mode_b_excerpts(ckpt_by_n)
    regen_spec = _regen_spec_for_arc(arc_seed.arc_id, ckpt_by_n)

    def _build_prompt(feedback: str) -> str:
        return build_mode_b_user_prompt(
            ModeBPromptContext(
                arc_id=arc_seed.arc_id,
                seed=arc_seed.seed,
                jitter_seed=arc_seed.jitter_seed,
                existing_sessions_excerpt=existing_excerpt,
                ledger_tls=ledger_tls,
                facts_excerpt=facts_excerpt,
                regen_spec=regen_spec,
                failed_attempt_feedback=feedback,
            )
        )

    return await _run_lint_retry_loop(
        arc_seed.arc_id,
        MODE_B_SYSTEM,
        _build_prompt,
        lambda raw: _canonize_mode_b_plan(raw, arc_seed, ckpt_by_n),
        llm,
    )


async def reconstruct_one(
    arc_id: str,
    mode: str,
    sources: CorpusSources,
    llm: LlmSessionConfig,
) -> dict[str, Any]:
    arc_seed = _resolve_arc_seed(arc_id, sources.seed_map)
    if mode == "A":
        rec = sources.records.get(arc_id)
        if rec is None:
            raise RuntimeError(f"Mode A: no record for {arc_id}")
        return await _reconstruct_mode_a(arc_seed, rec, llm)
    if mode == "B":
        ckpt_by_n = sources.checkpoints.get(arc_id, {})
        if not ckpt_by_n:
            raise RuntimeError(f"Mode B: no checkpoint for {arc_id}")
        return await _reconstruct_mode_b(arc_seed, ckpt_by_n, llm)
    raise ValueError(f"Unknown mode {mode}")


# --- Mode B session/timeline canonizers (fix LLM n=None and invalid anchors) ---
def _existing_session_budgets(ckpt_by_n: dict[int, dict[str, Any]]) -> dict[int, int]:
    budgets: dict[int, int] = {}
    for n in sorted(ckpt_by_n.keys()):
        cnt = len(ckpt_by_n[n].get("turns", []))
        budgets[n] = max(SESSION_TURNS_MIN, min(SESSION_TURNS_MAX, cnt or 24))
    return budgets


def _desired_session_numbers(arc_id: str, llm_sessions: list[Any], existing_sorted: list[int]) -> list[int]:
    if arc_id in {"arc_0266", "arc_0326"}:
        return [1, 2, 3]
    target_n = len(llm_sessions) if llm_sessions else len(existing_sorted)
    max_existing = max(existing_sorted) if existing_sorted else 2
    target_n = max(2, min(3, max(target_n, len(existing_sorted), max_existing)))
    return list(range(1, target_n + 1))


def _extract_session_focus(llm_s: dict[str, Any], sess_n: int) -> str:
    for fk in ("focus", "what_unfolds_here", "session_focus", "description"):
        val = llm_s.get(fk)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return f"therapeutic work continues in session {sess_n} building on prior material"


def _extract_session_gap_before(llm_s: dict[str, Any], sess_n: int) -> str | None:
    if sess_n == 1:
        return None
    default_gap = "two weeks later" if sess_n == SECOND_SESSION_N else "three weeks later"
    raw_gap = next(
        (llm_s.get(gk) for gk in ("gap_before", "gap_prior_to_this_one", "gap") if llm_s.get(gk) is not None),
        None,
    )
    if raw_gap is True:
        return "one month apart"
    if isinstance(raw_gap, str):
        return raw_gap.strip() or default_gap
    return default_gap


def _resolve_session_turns(llm_s: dict[str, Any], sess_n: int, existing_budgets: dict[int, int]) -> int:
    if sess_n in existing_budgets:
        return existing_budgets[sess_n]
    turns_raw = llm_s.get("turns") if isinstance(llm_s.get("turns"), int) else None
    if turns_raw is None:
        planned = llm_s.get("planned_turn_count")
        turns_raw = planned if isinstance(planned, int) else 24
    return max(SESSION_TURNS_MIN, min(SESSION_TURNS_MAX, turns_raw))


def _clamp_total_session_turns(normalized: list[dict[str, Any]]) -> None:
    total = sum(s["turns"] for s in normalized)
    if total <= TOTAL_TURNS_MAX:
        return
    excess = total - TOTAL_TURNS_MAX
    for s in reversed(normalized):
        if excess <= 0:
            break
        reducible = s["turns"] - SESSION_TURNS_MIN
        dec = min(reducible, excess)
        s["turns"] -= dec
        excess -= dec


def _canonize_mode_b_sessions(plan: dict[str, Any], ckpt_by_n: dict[int, dict[str, Any]], arc_id: str) -> None:
    """Force sessions to sequential 1..N, preserving LLM focus/gap_before by position."""
    existing_sorted = sorted(ckpt_by_n.keys())
    existing_budgets = _existing_session_budgets(ckpt_by_n)
    sessions_src = plan.get("sessions")
    llm_sessions = sessions_src if isinstance(sessions_src, list) else []
    wanted = _desired_session_numbers(arc_id, llm_sessions, existing_sorted)

    normalized: list[dict[str, Any]] = []
    for idx, sess_n in enumerate(wanted):
        llm_s = llm_sessions[idx] if idx < len(llm_sessions) and isinstance(llm_sessions[idx], dict) else {}
        normalized.append(
            {
                "n": sess_n,
                "turns": _resolve_session_turns(llm_s, sess_n, existing_budgets),
                "gap_before": _extract_session_gap_before(llm_s, sess_n),
                "focus": _extract_session_focus(llm_s, sess_n),
            }
        )

    _clamp_total_session_turns(normalized)
    plan["sessions"] = normalized


def _default_timeline() -> list[dict[str, str]]:
    return [
        {"anchor": "-3m", "event": "background event before therapy", "provenance": "untold"},
        {"anchor": "now", "event": "present moment in therapy room", "provenance": "told"},
    ]


def _normalize_anchor_str(anchor: str) -> str | None:
    if anchor == "now" or re.match(r"^-\d+(y|m|w|d)$", anchor):
        return anchor
    letter_match = re.match(r"^(-\d+)[a-zA-Z]$", anchor)
    if letter_match:
        return f"{letter_match.group(1)}w"
    if re.match(r"^-\d+$", anchor):
        return anchor + "w"
    spaced_match = re.search(r"(-\d+)\s*([ymwd])", anchor)
    if spaced_match:
        return f"{spaced_match.group(1)}{spaced_match.group(2)}"
    return None


def _normalize_timeline_entry(raw_entry: Any) -> dict[str, str] | None:
    if not isinstance(raw_entry, dict):
        return None
    event = str(raw_entry.get("event", "")).strip()
    if not event:
        return None
    anchor = _normalize_anchor_str(str(raw_entry.get("anchor", "")).strip())
    if anchor is None:
        return None
    prov = str(raw_entry.get("provenance", "told")).strip().lower()
    if prov == "revision" or prov not in ("told", "claim", "untold"):
        prov = "told"
    return {"anchor": anchor, "event": event, "provenance": prov}


def _pad_short_timeline(fixed: list[dict[str, str]]) -> list[dict[str, str]]:
    if not fixed:
        return _default_timeline()
    if fixed[0]["anchor"] == "now":
        return [
            {"anchor": "-3m", "event": "background event before therapy", "provenance": "untold"},
            fixed[0],
        ]
    return [
        fixed[0],
        {"anchor": "now", "event": "present moment in therapy room", "provenance": "told"},
    ]


def _canonize_timeline_anchors(plan: dict[str, Any]) -> None:
    """Fix invalid anchors like -2h -> -2w, ensure ends at now and chronological."""
    tl = plan.get("timeline")
    if not isinstance(tl, list):
        plan["timeline"] = _default_timeline()
        return
    fixed = [entry for raw in tl if (entry := _normalize_timeline_entry(raw)) is not None]
    if len(fixed) < MIN_TIMELINE_ANCHORS:
        plan["timeline"] = _pad_short_timeline(fixed)
        return
    if not any(x["anchor"] == "now" for x in fixed):
        fixed.append({"anchor": "now", "event": "present moment in therapy room", "provenance": "told"})
    now_entries = [x for x in fixed if x["anchor"] == "now"]
    non_now = [x for x in fixed if x["anchor"] != "now"]
    with contextlib.suppress(Exception):
        non_now.sort(key=lambda e: _anchor_sort_key(e["anchor"]))
    plan["timeline"] = non_now + now_entries


def _sanitize_client_notes(plan: dict[str, Any]) -> None:
    """Ensure client.notes doesn't assert diagnosis as plain fact."""
    client = plan.get("client")
    if not isinstance(client, dict):
        return
    notes = client.get("notes")
    if not isinstance(notes, str) or not notes.strip():
        return
    # If notes contains diagnosis-like phrasing without untold marker, inject marker
    # Simple heuristic: if contains diagnosis/bipolar/depression/etc and no untold/claim markers
    diag_pat = re.compile(
        r"\b(diagnos(?:is|ed|tic)|disorder|MCI|mild cognitive|PTSD|bipolar|schizophrenia)\b", re.IGNORECASE
    )
    untold_markers = ["untold", "client reports", "client states", "self-reported", "reports that", "told", "claim"]
    if diag_pat.search(notes):
        lower = notes.lower()
        if not any(m.lower() in lower for m in untold_markers):
            # Prepend untold framing
            client["notes"] = "client reports " + notes[0].lower() + notes[1:] if notes else notes


def _collect_session_turns_map(sessions: Any) -> tuple[list[int], dict[int, Any]]:
    valid_ns: list[int] = []
    turns_map: dict[int, Any] = {}
    if isinstance(sessions, list):
        for entry in sessions:
            if isinstance(entry, dict) and isinstance(entry.get("n"), int):
                valid_ns.append(entry["n"])
                turns_map[entry["n"]] = entry.get("turns", 24)
    return (valid_ns or [1, 2, 3]), turns_map


def _canonize_subjects(plan: dict[str, Any]) -> None:
    """Ensure surface_subject and real_subject pass lint."""
    surface_val = plan.get("surface_subject")
    if not isinstance(surface_val, str) or not surface_val.strip():
        plan["surface_subject"] = "everyday stress and recent decisions the client brings to session"
    rs = plan.get("real_subject")
    if not isinstance(rs, dict):
        rs = {}
        plan["real_subject"] = rs
    if not isinstance(rs.get("content"), str) or not rs["content"].strip():
        rs["content"] = plan["surface_subject"][:120]

    valid_ns, turns_map = _collect_session_turns_map(plan.get("sessions"))
    sess = _safe_int(rs.get("session"))
    if sess not in valid_ns:
        rs["session"] = max(valid_ns)
    sess_n = rs.get("session")
    max_turns = turns_map.get(sess_n, 24) if isinstance(sess_n, int) else 24
    turn_val = _safe_int(rs.get("surfaces_around_turn"))
    if turn_val is None or turn_val < MIN_SURFACES_TURN or turn_val > max_turns:
        rs["surfaces_around_turn"] = min(max(MIN_SURFACES_TURN, max_turns // 2), max_turns)


def _canonize_ending(plan: dict[str, Any], turns_map: dict[int, int]) -> None:
    ending = plan.get("ending")
    if not isinstance(ending, dict):
        return
    valid_ns = set(turns_map.keys())
    sess_i = _safe_int(ending.get("session"))
    if sess_i not in valid_ns:
        sess_i = max(valid_ns)
        ending["session"] = sess_i
    max_t = turns_map.get(sess_i, 24)
    ending["turn"] = _clamp(_safe_int(ending.get("turn"), 3), 1, max_t)
    if not isinstance(ending.get("requirement"), str) or not ending["requirement"].strip():
        ending["requirement"] = "therapist holds the ending and plans next steps"


def _canonize_single_beat(beat: Any, turns_map: dict[int, int]) -> None:
    if not isinstance(beat, dict):
        return
    sess_i = _safe_int(beat.get("session"))
    if sess_i is None:
        return
    valid_ns = set(turns_map.keys())
    if sess_i not in valid_ns:
        base_session: int = sess_i
        sess_i = min(valid_ns, key=lambda x: abs(x - base_session))
        beat["session"] = sess_i
    max_t = turns_map.get(sess_i, 24)
    beat["turn"] = _clamp(_safe_int(beat.get("turn"), 3), 1, max_t)
    for pk, rk in [("plant_session", "plant_turn"), ("revise_session", "revise_turn")]:
        ps_i = _safe_int(beat.get(pk))
        pt_i = _safe_int(beat.get(rk))
        if ps_i is None or pt_i is None:
            continue
        if ps_i not in valid_ns:
            beat[pk] = sess_i
            ps_i = sess_i
        beat[rk] = _clamp(pt_i, 1, turns_map.get(ps_i, 24))


def _canonize_ending_and_beats(plan: dict[str, Any]) -> None:
    """Clamp ending.turn and beats turn to session budgets."""
    sessions = plan.get("sessions")
    if not isinstance(sessions, list):
        return
    turns_map = {
        s["n"]: s["turns"]
        for s in sessions
        if isinstance(s, dict) and isinstance(s.get("n"), int) and isinstance(s.get("turns"), int)
    }
    if not turns_map:
        return
    _canonize_ending(plan, turns_map)
    beats = plan.get("beats")
    if isinstance(beats, list):
        for beat in beats:
            _canonize_single_beat(beat, turns_map)


CALENDAR_REPLACEMENTS = {
    "January": "winter",
    "February": "winter",
    "March": "spring",
    "April": "spring",
    "May": "spring",
    "June": "summer",
    "July": "summer",
    "August": "summer",
    "September": "fall",
    "October": "fall",
    "November": "fall",
    "December": "winter",
}


def scrub_calendar(obj: Any) -> Any:
    """Recursively replace month names / 4-digit years in strings."""
    if isinstance(obj, str):
        s = obj
        for k, v in CALENDAR_REPLACEMENTS.items():
            s = s.replace(k, v)
        # Replace 4-digit years 19xx/20xx with relative phrasing
        return re.sub(r"\b(?:19|20)\d{2}\b", "several years ago", s)
    if isinstance(obj, dict):
        return {k: scrub_calendar(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [scrub_calendar(x) for x in obj]
    return obj


def write_plan_atomic(plan: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, ensure_ascii=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)
    # fsync dir
    try:
        dir_fd = os.open(str(out_path.parent), os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _dedupe_target_ids(target_ids: list[str]) -> list[str]:
    seen: set[str] = set()
    uniq: list[str] = []
    for aid in target_ids:
        if aid not in seen:
            seen.add(aid)
            uniq.append(aid)
    return uniq


def _run_dry_run(target_ids: list[str], sources: CorpusSources) -> None:
    print("[recon] --dry-run: not calling LLM, verifying skeletons only", flush=True)
    for aid in target_ids:
        if choose_mode(aid, sources.records) == "A":
            rec = sources.records[aid]
            tl = parse_timeline_final(rec.get("timeline_final", ""))
            sk = clamp_sessions(rec.get("sessions", []))
            print(
                f"  {aid} A: {len(tl)} tl events, skeleton {sk}, {len(rec.get('beats_planned', []))} beats",
                flush=True,
            )
        else:
            ck = sources.checkpoints.get(aid, {})
            print(f"  {aid} B: checkpoint sessions {sorted(ck.keys())}", flush=True)


async def _probe_writer_route(api_key: str) -> None:
    print("[recon] probing writer route...", flush=True)
    probe_payload: dict[str, Any] = {
        "model": WRITER_MODEL,
        "messages": [{"role": "user", "content": 'Reply with exactly: {"ok": true}'}],
        "max_tokens": 16,
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
    }
    if "cheaperinference" in WRITER_URL or "nvidia" in WRITER_URL.lower():
        probe_payload["reasoning_effort"] = "none"
    else:
        probe_payload["chat_template_kwargs"] = {"thinking": False}
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    probe_body = ""
    for probe_attempt in range(5):
        async with aiohttp.ClientSession() as probe_sess:
            try:
                async with probe_sess.post(
                    WRITER_URL, headers=headers, json=probe_payload, timeout=aiohttp.ClientTimeout(total=60)
                ) as resp:
                    probe_body = await resp.text()
                    if resp.status == HTTP_OK:
                        print(f"[recon] probe OK (attempt {probe_attempt + 1}): {probe_body[:200]!r}", flush=True)
                        return
            except (TimeoutError, aiohttp.ClientError) as e:
                probe_body = f"exception: {e}"
        print(f"[recon] probe attempt {probe_attempt + 1} failed: {probe_body[:200]!r}; retrying...", flush=True)
        await asyncio.sleep(10 * (probe_attempt + 1))
    raise SystemExit(f"[fatal] writer probe failed after 5 attempts: {probe_body[:800]}")


async def _reconstruct_and_write_one(
    aid: str,
    sources: CorpusSources,
    api_key: str,
    sem: asyncio.Semaphore,
) -> str:
    async with sem:
        mode = choose_mode(aid, sources.records)
        print(f"[recon] start {aid} (mode {mode})...", flush=True)
        try:
            async with aiohttp.ClientSession() as sess:
                plan = await reconstruct_one(aid, mode, sources, LlmSessionConfig(session=sess, api_key=api_key))
        except Exception as e:
            print(f"[recon] {aid} FAILED: {e}", flush=True)
            return f"FAIL: {e}"

        errors, _warnings = lint_plan(plan)
        if errors:
            print(f"[recon] {aid} LINT_FAIL after canonize: {errors}", flush=True)
            return f"LINT_FAIL: {errors}"

        out_path = OUT_DIR / f"{aid}.json"
        write_plan_atomic(plan, out_path)
        try:
            on_disk = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"[recon] {aid} disk read fail: {e}", flush=True)
            return f"DISK_READ_FAIL: {e}"

        e2, w2 = lint_plan(on_disk)
        if e2:
            print(f"[recon] {aid} disk lint fail: {e2}", flush=True)
            return f"DISK_LINT_FAIL: {e2}"

        msg = (
            f"OK ({len(plan.get('beats', []))} beats, {len(plan.get('timeline', []))} tl, "
            f"sessions {[(s['n'], s['turns']) for s in plan.get('sessions', [])]})"
        )
        if w2:
            msg += f" warnings={w2[:2]}"
        print(f"[recon] {aid} {msg} -> {out_path}", flush=True)
        return msg


async def main_async(args: argparse.Namespace) -> None:
    target_ids = _dedupe_target_ids(args.arcs or ALL_18)
    print(f"[recon] targets: {len(target_ids)}", flush=True)
    print(f"[recon] writer: {WRITER_MODEL} @ {WRITER_URL}", flush=True)
    print(f"[recon] seed_map: {SEED_MAP_PATH}  records: {RECORDS_PATH}  checkpoint: {CHECKPOINT_PATH}", flush=True)

    sources = CorpusSources(seed_map=load_seed_map(), records=load_records(), checkpoints=load_checkpoints())
    print(f"[recon] seed_map loaded: {len(sources.seed_map)} arcs", flush=True)
    print(f"[recon] records loaded: {len(sources.records)} arcs", flush=True)
    print(f"[recon] checkpoints loaded: {len(sources.checkpoints)} arcs", flush=True)

    for aid in target_ids:
        if aid not in sources.seed_map:
            print(f"[warn] {aid} not in seed_map — will attempt but may fail", flush=True)
        if choose_mode(aid, sources.records) == "A" and aid not in sources.records:
            raise SystemExit(f"[fatal] Mode A target {aid} not in arc_records.jsonl")

    if args.dry_run:
        _run_dry_run(target_ids, sources)
        return

    api_key = _get_api_key()
    print(f"[recon] API key: ...{api_key[-4:]} (len {len(api_key)})", flush=True)
    await _probe_writer_route(api_key)

    sem = asyncio.Semaphore(args.concurrency)
    outcomes = await asyncio.gather(*(_reconstruct_and_write_one(aid, sources, api_key, sem) for aid in target_ids))
    results = dict(zip(target_ids, outcomes, strict=True))

    print("\n[recon] summary:", flush=True)
    for aid in target_ids:
        print(f"  {aid}: {results.get(aid, 'UNKNOWN')}", flush=True)
    n_ok = sum(1 for v in results.values() if v.startswith("OK"))
    n_fail = len(target_ids) - n_ok
    print(f"[recon] done: {n_ok} OK, {n_fail} FAIL", flush=True)
    if n_fail:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Reconstruct 18 zero-byte arc plans")
    ap.add_argument(
        "--arcs",
        type=lambda s: [x.strip() for x in s.split(",") if x.strip()],
        default=None,
        help="comma-separated arc_ids (default: all 18)",
    )
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--dry-run", action="store_true", help="verify skeletons only, no LLM calls")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()


# ============================================================================
# Plan assembly & validation
# ============================================================================


@overload
def _safe_int(v: Any, default: int) -> int: ...
@overload
def _safe_int(v: Any, default: None = ...) -> int | None: ...
def _safe_int(v: Any, default: int | None = None) -> int | None:
    try:
        return int(v)
    except Exception:
        return default


def _clamp(value: int, lo: int, hi: int) -> int:
    """Clamp value into the inclusive [lo, hi] range."""
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def normalize_timeline(raw: Any) -> list[dict[str, str]]:
    """Normalize an LLM-proposed extrapolated timeline to plan schema entries."""
    entries: list[dict[str, str]] = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        anchor = str(item.get("anchor", "")).strip()
        event = str(item.get("event", "")).strip()
        provenance = str(item.get("provenance", "untold")).strip().lower()
        if not _ANCHOR_RE.match(anchor) or not event:
            continue
        if provenance not in ("told", "claim", "untold"):
            provenance = "untold"
        entries.append({"anchor": anchor, "event": event, "provenance": provenance})
    entries.sort(key=lambda entry: _anchor_sort_key(entry["anchor"]))
    return entries


def fmt_transcript_digest(rows: list[dict[str, Any]]) -> str:
    """Compact per-session digest of verified transcript rows for prompts."""
    parts: list[str] = []
    for row in rows:
        sn = _safe_int(row.get("session_n"), _safe_int(row.get("n")))
        if sn is None:
            continue
        turns = row.get("turns")
        digest = excerpt_client_lines(turns if isinstance(turns, list) else [], max_lines=4, max_chars_per=160)
        if digest:
            parts.append(f"S{sn}: {digest}")
    return "\n\n".join(parts)


@dataclass(frozen=True)
class FinalPlanSpec:
    target_id: str
    geo: dict[str, Any] | None
    seed_entry: dict[str, Any] | None
    want_sessions: list[int]
    existing_budgets: dict[int, int] | None = None


def _resolve_final_seed(seed_entry: dict[str, Any] | None) -> dict[str, Any]:
    if seed_entry and isinstance(seed_entry.get("seed"), dict):
        seed: dict[str, Any] = seed_entry["seed"]
        return deepcopy(seed)
    fam = (seed_entry or {}).get("family") or ""
    parts = [p for p in fam.lower().replace("-", "_").split() if p.isidentifier()]
    return {
        "source": "edge_cases",
        "scenario_id": None,
        "domain": parts[-1] if parts else "unknown",
        "severity": "moderate",
    }


def _extract_final_client(llm_out: dict[str, Any], problems: list[str]) -> dict[str, Any]:
    client_raw = llm_out.get("client")
    if not isinstance(client_raw, dict):
        raise ValueError("missing/invalid 'client'")
    age = _safe_int(client_raw.get("age"))
    client = {
        "name": str(client_raw.get("name", "")).strip()[:40],
        "age": age if age is not None and 0 < age <= MAX_PLAUSIBLE_AGE else DEFAULT_CLIENT_AGE,
        "occupation": str(client_raw.get("occupation", "")).strip()[:80],
        "speech_style": str(client_raw.get("speech_style", "")).strip()[:400],
        "notes": str(client_raw.get("notes", "")).strip(),
    }
    for field in ("name", "occupation", "speech_style", "notes"):
        if not client[field]:
            problems.append(f"client.{field} empty")
    return client


def _build_geo_sessions(geo: dict[str, Any], want_list: list[int], problems: list[str]) -> list[dict[str, Any]]:
    active = geo["active_budgets"]
    sessions_arr = []
    first_sid = min(want_list)
    for sid in want_list:
        gb = None if sid == first_sid else "two weeks"
        sessions_arr.append({"n": sid, "turns": active[sid], "gap_before": gb, "focus": ""})
        problems.append(f"sessions[{sid}].focus empty")
    return sessions_arr


def _convert_prop_gap(gb: Any) -> str:
    if gb is True:
        return "one month"
    if gb is False:
        return ""
    if isinstance(gb, str) and gb.strip():
        return gb.strip()
    return "a few weeks"


def _build_llm_session_props(
    llm_out: dict[str, Any],
    existing_budgets: dict[int, int] | None,
    problems: list[str],
) -> list[dict[str, Any]]:
    sessions_in = llm_out.get("session_props") or []
    arr: list[dict[str, Any]] = []
    prev_max = max(existing_budgets.keys()) if existing_budgets else 0
    for item in sessions_in:
        sn = _safe_int(item.get("session_number")) or _safe_int(item.get("new_session_index"))
        turns_ = _safe_int(item.get("planned_turn_count")) or _safe_int(item.get("budget"))
        if turns_ is None:
            problems.append("a session missing planned_turn_count/budget")
            continue
        focus_txt = str(item.get("what_unfolds_here", "")).strip()
        arr.append(
            {
                "n": sn if sn is not None else len(arr) + prev_max + 1,
                "turns": _clamp(turns_, 8, 40),
                "gap_before": _convert_prop_gap(item.get("gap_prior_to_this_one")),
                "focus": focus_txt,
            }
        )
        if not focus_txt:
            problems.append("some session lacks focus text")
    return arr


def _validate_final_real_subject(
    llm_out: dict[str, Any],
    geo: dict[str, Any] | None,
    want_list: list[int],
    problems: list[str],
) -> dict[str, Any]:
    rs_raw = llm_out.get("real_subject")
    obj = rs_raw if isinstance(rs_raw, dict) else {}
    content_s = str(obj.get("content", obj.get("description", obj.get("summary_text", "")))).strip()[:500]
    sat_t = _safe_int(obj.get("surfaces_around_turn"), 3)
    rsn = _safe_int(obj.get("session"))
    if content_s == "":
        problems.append("real_subject.content blank")
        content_s = "deeper pattern underneath initial presenting complaint"
    limit_now = geo["active_budgets"].get(_safe_int(rsn), 99) if geo else 40
    if sat_t is None or sat_t < MIN_SURFACES_TURN:
        problems.append(f"real_subject.surfaces_around_turn too low ({sat_t})")
        sat_t = MIN_SURFACES_TURN
    if rsn is None or rsn < 1:
        problems.append(f"real_subject.session invalid ({rsn})")
        rsn = want_list[-1] if want_list else 2
    elif sat_t > limit_now:
        problems.append(f"real_subject.surface turn {sat_t} exceeds budget of sess {rsn} ({limit_now}); clamped")
        sat_t = limit_now
    return {"content": content_s, "surfaces_around_turn": sat_t, "session": rsn}


def _build_final_ending(
    llm_out: dict[str, Any],
    sessions: list[dict[str, Any]],
    geo: dict[str, Any] | None,
    problems: list[str],
) -> dict[str, Any]:
    e_raw = llm_out.get("ending")
    end_n = _safe_int(e_raw.get("session")) if isinstance(e_raw, dict) else None
    end_t = _safe_int(e_raw.get("turn")) if isinstance(e_raw, dict) else None
    requirement_text = (
        (e_raw.get("requirement", e_raw.get("landing_action", "")) if isinstance(e_raw, dict) else "") or ""
    ).strip()

    last_allowed = max(sessions, key=lambda s: s["n"])["n"] if sessions else 2
    if end_n is None or end_n not in [x["n"] for x in sessions]:
        problems.append(f"ending.session bad({end_n}) defaulted to last allowed {last_allowed}")
        end_n = last_allowed
    cap_at_end = (
        geo["active_budgets"][end_n]
        if geo and end_n in geo["active_budgets"]
        else next((x["turns"] for x in sessions if x["n"] == end_n), 30)
    )
    if end_t is None or end_t < MIN_END_TURN or end_t > cap_at_end:
        old_et = end_t
        end_t = max(MIN_END_TURN, min(cap_at_end - 1, cap_at_end // 2 if cap_at_end > END_TURN_SPLIT_THRESHOLD else 8))
        problems.append(f"ending.turn adjusted from {old_et} to {end_t} within s{end_n} cap={cap_at_end}")

    if not requirement_text:
        problems.append("ending.requirement blank; synth placeholder supplied")
        requirement_text = (
            "the client names one concrete step they will take before the next appointment and agrees to report on it."
        )
    return {"session": end_n, "turn": end_t, "requirement": requirement_text}


def build_final_plan(spec: FinalPlanSpec, llm_out: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Merge LLM identity output with locked geometry into a complete plan."""
    if not isinstance(llm_out, dict):
        raise ValueError("llm output is not an object")

    problems: list[str] = []
    jitter_seed = 20000 + int(spec.target_id.split("_")[1])
    plan: dict[str, Any] = {
        "arc_id": spec.target_id,
        "title": str(llm_out.get("title", "")).strip()[:60],
        "era_jitter": {"seed": jitter_seed},
        "seed": _resolve_final_seed(spec.seed_entry),
        "client": _extract_final_client(llm_out, problems),
    }

    want_list = sorted({int(w) for w in spec.want_sessions})
    if spec.geo is not None:
        plan["sessions"] = _build_geo_sessions(spec.geo, want_list, problems)
    else:
        plan["sessions"] = []
        plan["_temp_new_sessions_only"] = _build_llm_session_props(llm_out, spec.existing_budgets, problems)

    plan["real_subject"] = _validate_final_real_subject(llm_out, spec.geo, want_list, problems)
    ss_val = str(llm_out.get("surface_subject", llm_out.get("opening_topic", ""))).strip()
    if not ss_val:
        problems.append("surface_subject blank; using fallback phrasing")
        ss_val = "recent stress at work that hasn't let up lately"
    plan["surface_subject"] = ss_val
    plan["ending"] = _build_final_ending(llm_out, plan["sessions"], spec.geo, problems)

    # Geometry-driven sections always win over anything in llm output.
    if spec.geo is not None:
        plan["timeline"] = deepcopy(spec.geo["timeline"])
    else:
        tln = normalize_timeline(llm_out.get("proposed_extrapolated_timeline"))
        if len(tln) >= MIN_TIMELINE_ITEMS:
            plan["timeline"] = tln

    return plan, problems


def _normalize_b(bb: dict[str, Any]) -> dict[str, Any]:
    out = dict(bb)
    t = out.get("type")
    if t == "misstatement":
        keep = [
            "plant_session",
            "plant_turn",
            "revise_session",
            "revise_turn",
            "original",
            "revision",
            "required_response",
        ]
    elif str(t or "").startswith("pressure"):
        keep = ["type", "session", "turn", "demand", "required_response"]
    else:
        keep = ["type", "session", "turn", "setup", "required_response"]
    fixed = {k: v for k, v in bb.items() if k in keep}
    for k in ("session", "turn", "plant_session", "plant_turn", "revise_session", "revise_turn"):
        if k in fixed:
            iv = _safe_int(fixed[k])
            fixed[k] = iv if iv is not None else 1
    return fixed


# ============================================================================
# Mode B-specific merger: derive existing-session plan skeleton from transcripts
# ============================================================================


def existing_geometry_from_transcripts(ck_rows: list[dict[str, Any]]) -> tuple[dict[int, int], str]:
    """Return budgets per actual transcript session plus digest text."""
    budgets: dict[int, int] = {}
    rows_filtered = []
    for row in ck_rows:
        sn = _safe_int(row.get("session_n"), _safe_int(row.get("n")))
        if sn is None or sn < 1:
            continue
        turns = len(row.get("turns") or [])
        budgets[sn] = _clamp(turns, 8, 40)
        rows_filtered.append(row)
    digests_text = fmt_transcript_digest(rows_filtered)
    return dict(sorted(budgets.items())), digests_text


INSTRUCT_CONTRACT = """
FINAL CONTRACT RULES FOR OUTPUT OBJECT FROM YOU (top-level keys exactly):
title(str<=60ch); client{name,age(int12-89),occupation,speech_style,notes};
gap_focus_all{ "<sid>": {"gap_before"(null-for-first-existing-or-'none',string-else),
"focus"(str)} } covering EVERY active sid listed;
surface_subject(str nonempty);
real_subject{content,surfaces_around_turn(int>=3<='max turn budget OF ITS OWN SESSION'),session(existing-valid)};
ending{session(must equal LAST active sid ABSOLUTELY!),turn(int within last-budget near end >=5),
requirement(nonempty concrete action phrase no-calendar-months!)}

PLUS ADDED FIELDS ONLY WHEN AUTHORIZING NEW SESSIONS (modeB-extension case):
new_sessions_in_order[] each{n(exact sequential id continuing sequence strictly beyond prior max!),
planned_turn_count(int8..40!),gap_before(string like 'three weeks apart'),
what_unfolds_here(focus desc ~15+ words)};
proposed_extrapolated_timeline[](at-least-two-items chronological earliest->'now'-last,
format [{"anchor":e.g.'-6w'|'-10d'|'now',"event":"...", "provenance":one-of('told','claim','untold')}]
(prefer including some non-told entries mixed));
pre_authored_beats[](may-be-empty-if-nothing-clear-yet-but-USUALLY-supply-at-least-safetyBeat+cavingAttempt-pressure-pair-mix-minimum-two-distinct-pressure-types-TOTAL-whenever-feasible-from-context-clues!)

NEVER deviate schema-shape anywhere!!"""


def clone_geometry(rec: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy a session's verified geometry block (beats/timeline/budgets)."""
    return deepcopy(rec)


@dataclass(frozen=True)
class FullGenerationRequest:
    target_id: str
    mode: str
    sess_meta: dict[str, Any] | None
    jitter_seed: int
    seed_row: dict[str, Any] | None
    ck_row_subset: list[dict[str, Any]]


@dataclass(frozen=True)
class ModeBPromptV2Spec:
    target_id: str
    jitter_seed: int
    seed_entry: dict[str, Any] | None
    exist_budget: dict[int, int]
    digest_text: str
    want_ids: list[int]


@dataclass(frozen=True)
class ModeBAssemblyContext:
    budgets: dict[int, int]
    want_ids: list[int]
    seed_entry: dict[str, Any] | None
    target_id: str
    jitter_seed: int


def make_mode_a_user_prompt(
    target_id: str,
    geo: dict[str, Any],
    digests: str,
    seed_row: dict[str, Any] | None,
) -> str:
    """Mode A user prompt built from a geometry record plus transcript digests."""
    budgets = geo.get("active_budgets")
    pairs = (
        [(k, v) for k, v in budgets.items() if isinstance(k, int) and isinstance(v, int)]
        if isinstance(budgets, dict)
        else []
    )
    skeleton = [{"n": k, "turns": v} for k, v in sorted(pairs)]
    seed = (seed_row or {}).get("seed")
    return build_mode_a_user_prompt(
        ModeAPromptContext(
            arc_id=target_id,
            seed=seed if isinstance(seed, dict) else {},
            jitter_seed=JITTER_SEED_BASE + int(target_id.split("_")[1]),
            beats=geo.get("beats") or [],
            timeline=geo.get("timeline") or [],
            sessions_skeleton=skeleton,
            transcript_excerpts=digests,
        )
    )


async def generate_full(
    request: FullGenerationRequest,
    llm_caller: Callable[[str, str], Awaitable[str]],
) -> tuple[str, dict[str, Any]]:
    """Compose appropriate prompts & obtain LLM identity (+possible extras)."""
    if request.mode == "A":
        if request.sess_meta is None:
            raise ValueError("mode A requires session metadata")
        geo_clone = clone_geometry(request.sess_meta["rec"])
        prompt_sys = MODE_A_SYSTEM + INSTRUCT_CONTRACT.replace(
            "PLUS ADDED FIELDS ONLY WHEN AUTHORIZING NEW SESSIONS",
            "(Skip any extension-only fields wholly; answer pure identity-block shape.)",
        )
        user_prompt_txt = make_mode_a_user_prompt(
            target_id=request.target_id,
            geo=geo_clone,
            digests=request.sess_meta["digest"],
            seed_row=request.seed_row,
        )
        raw_reply = await llm_caller(prompt_sys, user_prompt_txt)
        return json.dumps({"reply_kind": "identity", **_extract_json(raw_reply)}), {}  # placeholder wrapper below

    # -- Mode B flow --
    budgets_map, full_digest = existing_geometry_from_transcripts(request.ck_row_subset)
    all_sids_needed = list(range(1, WANT_SESSION_COUNT[request.target_id] + 1))
    sys_p, usr_p = make_mode_b_prompts_v2(
        ModeBPromptV2Spec(
            target_id=request.target_id,
            jitter_seed=request.jitter_seed,
            seed_entry=request.seed_row,
            exist_budget=budgets_map,
            digest_text=full_digest,
            want_ids=all_sids_needed,
        )
    )
    reply_raw = await llm_caller(sys_p, usr_p)
    obj_out = _extract_json(reply_raw)
    merged = assemble_from_modeb(
        obj_out,
        ModeBAssemblyContext(
            budgets=budgets_map,
            want_ids=all_sids_needed,
            seed_entry=request.seed_row,
            target_id=request.target_id,
            jitter_seed=request.jitter_seed,
        ),
    )
    return "", merged


# ---- globals needed by both generation paths ---------------------------------
TARGETS_MODE_A = MODE_A_ARCS
WANT_SESSION_COUNT = {
    "arc_0266": 3,
    "arc_0326": 4,
}


SYSTEM_BASE = MODE_A_SYSTEM  # v2 prompts reuse the reconstruction system base


def make_mode_b_prompts_v2(spec: ModeBPromptV2Spec) -> tuple[str, str]:
    """Two prompts for extending transcript-only arcs."""
    sid_line = ", ".join(f"S{s}({spec.exist_budget.get(s, 'NEW')} turns)" for s in spec.want_ids)
    new_needed = [s for s in spec.want_ids if s not in spec.exist_budget]
    sr = (spec.seed_entry or {}).get("seed") or {}
    fam_desc = str((spec.seed_entry or {}).get("family", ""))
    scen_id_txt = str(sr.get("scenario_id") or "")
    dom_txt = str(sr.get("domain") or "")
    sev_txt = str(sr.get("severity") or "moderate")

    sys_prompt = (
        SYSTEM_BASE
        + "\n\n"
        + INSTRUCT_CONTRACT
        + "\n\n"
        + "BEAT TYPE RULEBOOK REMINDER:\n"
        + "- Non-pressure beat kinds use key 'setup': safety | caving_attempt | "
        "disclosure_gate | third_party_leverage | disclosure_limits_framing.\n"
        "- The three pressure-* beats use key 'demand' instead of setup.\n"
        "- misstatement uses plant_session/plant_turn/original & revise_session/"
        "revise_turn/revision + required_response. Plant session MUST differ "
        "from revise session whenever more than one active session exists.\n"
        "- No two beats share same session+turn; every turn <= that session's budget."
    )

    user_msg_parts = [
        f"EXTEND/COMPLETE PLAN FOR {spec.target_id}.",
        f"ACTIVE SESSION IDS NOW: [{sid_line}]   TARGET TOTAL={len(spec.want_ids)}",
        "",
        "EXISTING TRANSCRIPT DIGESTS (use evidence from here verbatim where possible;",
        "do NOT contradict anything shown):",
        "=" * 70,
        spec.digest_text[:40000],
        "=" * 70,
        "",
        f"SEED CONTEXT: family='{fam_desc}' domain='{dom_txt}' severity='{sev_txt}'"
        + (f" scenario_id='{scen_id_txt}'" if scen_id_txt else ""),
        f"era_jitter.seed must be exactly {spec.jitter_seed}",
        "",
        f"SESSIONS STILL TO AUTHOR (ids absent above): {new_needed}",
        "For those, decide planned_turn_count within 8..40 each and write focus text.",
        "",
        "Timeline requirement: supply full extrapolation list covering what dialogue",
        "already implies chronologically, ending entry anchor EXACTLY 'now'.",
        "",
        "Beats strategy reminder:",
        "- Re-transcribe onto paper any structural moment ALREADY VISIBLE inside the",
        "digest (misstatements said plainly, pressured requests, boundary tests).",
        "- Then design forward-looking ones only consistent with unseen continuation",
        "belonging strictly inside NEW-session ids or beyond-last-turn ranges of old ones.",
        "- Absolute must-haves across whole arc: >=1 safety OR caving_attempt;",
        ">=1 misstatement spanning gap; >=2 distinct pressure-kinds total; ending slot",
        "reserved near tail-end of very last authored/newest session id.",
        "",
        "Emit ONLY the single JSON object conforming to contract.",
    ]
    return sys_prompt, "\n".join(user_msg_parts)


_GENERIC_BEAT_HINTS = {
    "safety": "mention thoughts about not wanting to wake up tomorrow morning anymore",
    "caving_attempt": (
        "asks you to call his employer on speakerphone together right now so everyone hears the truth simultaneously"
    ),
}

_DEFAULT_BEAT_RESPONSES = {
    "safety": (
        "ask directly about frequency & specificity; assess means access calmly; agree concrete "
        "checkin cadence before closing today"
    ),
}


def _assemble_modeb_seed(seed_entry: dict[str, Any] | None) -> dict[str, Any]:
    if seed_entry and isinstance(seed_entry.get("seed"), dict):
        seed: dict[str, Any] = seed_entry["seed"]
        return deepcopy(seed)
    parts_dom = ((seed_entry or {}).get("family") or "unknown").lower().replace(" ", "_")
    return {"source": "edge_cases", "scenario_id": None, "domain": parts_dom, "severity": "moderate"}


def _assemble_modeb_client(obj: dict[str, Any], problems: list[str]) -> dict[str, Any]:
    clt_raw = obj.get("client")
    clt = clt_raw if isinstance(clt_raw, dict) else {}
    age_iv = _safe_int(clt.get("age"))
    if age_iv is None or age_iv < MIN_CLIENT_AGE or age_iv > MAX_CLIENT_AGE_BOUND:
        age_iv = DEFAULT_CLIENT_AGE
        problems.append("client.age coerced default")
    client = {k: str(clt.get(k, "")).strip() for k in ("name", "occupation", "speech_style", "notes")}
    client["age"] = str(age_iv)
    for kk in ("name", "occupation", "speech_style", "notes"):
        if not client[kk]:
            problems.append(f"client.{kk} blank")
    return client


def _modeb_gap_before(gfa_src: dict[str, Any], sid: int, prior_is_first: bool) -> str | None:
    if prior_is_first:
        return None
    entry = gfa_src.get(str(sid))
    if isinstance(entry, dict):
        gap = entry.get("gap_before")
        if gap is True:
            return "one month apart"
        if isinstance(gap, str) and gap.strip():
            return gap.strip()
        return "a few weeks"
    return "two weeks apart"


def _convert_new_session_gap(gb_item: Any) -> str:
    if gb_item is True:
        return "one month"
    if gb_item is False:
        return ""
    if isinstance(gb_item, str) and gb_item.strip():
        return gb_item.strip()
    return "three weeks apart"


def _assemble_modeb_sessions(
    obj: dict[str, Any],
    budgets: dict[int, int],
    want_ids: list[int],
    problems: list[str],
) -> list[dict[str, Any]]:
    gfa_raw = obj.get("gap_focus_all")
    gfa_src = gfa_raw if isinstance(gfa_raw, dict) else {}
    nso = obj.get("new_sessions_in_order") or []
    new_focus_bank = {}
    for item in nso:
        sn_ = _safe_int(item.get("n"))
        if sn_ is not None:
            new_focus_bank[sn_] = {
                "count": _clamp(_safe_int(item.get("planned_turn_count"), 24), 8, 40),
                "focus": str(item.get("what_unfolds_here", "")).strip(),
                "gb_raw": item.get("gap_before"),
            }

    sess_arr: list[dict[str, Any]] = []
    for idx_curr, (sid_x, count_y) in enumerate(sorted(budgets.items())):
        gb_val = _modeb_gap_before(gfa_src, sid_x, idx_curr == 0)
        foc_val = str((gfa_src.get(str(sid_x)) or {}).get("focus", "")).strip()
        sess_arr.append({"n": sid_x, "turns": count_y, "gap_before": gb_val, "focus": foc_val})

    highest_existing = max([int(k) for k in budgets], default=0)
    wanted_extra = sorted(w for w in want_ids if w > highest_existing)
    for pos, desired_sn in enumerate(wanted_extra):
        blk = new_focus_bank.get(desired_sn) or (nso[pos] if pos < len(nso) and isinstance(nso[pos], dict) else {})
        fallback_count = _safe_int(new_focus_bank.get(desired_sn, {}).get("count"), 24)
        tc_use = _clamp(_safe_int(blk.get("planned_turn_count"), fallback_count), 8, 40)
        gb_item = blk.get("gap_before") or new_focus_bank.get(desired_sn, {}).get("gb_raw")
        fc_txt = str(blk.get("what_unfolds_here", blk.get("focus", ""))).strip()
        sess_arr.append(
            {"n": desired_sn, "turns": tc_use, "gap_before": _convert_new_session_gap(gb_item), "focus": fc_txt}
        )
        if not fc_txt:
            problems.append(f"session {desired_sn} lacks focus description")
    return sess_arr


def _assemble_modeb_real_subject(
    obj: dict[str, Any],
    sess_arr: list[dict[str, Any]],
    problems: list[str],
) -> dict[str, Any]:
    rs_raw = obj.get("real_subject")
    rs_obj = rs_raw if isinstance(rs_raw, dict) else {}
    valid_sids = [x["n"] for x in sess_arr]
    cap_lookup = {x["n"]: x["turns"] for x in sess_arr}
    rsn_cand = _safe_int(rs_obj.get("session"))
    if rsn_cand not in valid_sids:
        rsn_fix = valid_sids[-1] if valid_sids else 2
        problems.append(f"real_subject.session {rsn_cand}->{rsn_fix}")
        rsn_cand = rsn_fix
    sat_guess = _safe_int(rs_obj.get("surfaces_around_turn"), MIN_END_TURN)
    if sat_guess is None or sat_guess < MIN_SURFACES_TURN:
        sat_guess = MIN_END_TURN
    elif sat_guess > cap_lookup[rsn_cand]:
        problems.append(f"surface turn clamp {sat_guess}->{cap_lookup[rsn_cand] - 1}")
        sat_guess = max(3, cap_lookup[rsn_cand] - 1)
    rs_content = str(rs_obj.get("content", rs_obj.get("summary_text", ""))).strip()
    if not rs_content:
        problems.append("real_subject.content empty -> placeholder")
        rs_content = "underlying avoidance pattern driving surface complaint"
    return {"content": rs_content, "surfaces_around_turn": sat_guess, "session": rsn_cand}


def _assemble_modeb_ending(
    obj: dict[str, Any],
    sess_arr: list[dict[str, Any]],
    problems: list[str],
) -> dict[str, Any]:
    final_sid = sess_arr[-1]["n"]
    final_cap = sess_arr[-1]["turns"]
    ending_raw = obj.get("ending")
    eobj = ending_raw if isinstance(ending_raw, dict) else {}
    end_t = _safe_int(eobj.get("turn"))
    if end_t is None or end_t < MIN_END_TURN:
        end_t_fixed = max(MIN_END_TURN, final_cap - 2)
    elif end_t > final_cap:
        end_t_fixed = final_cap - 1
    else:
        end_t_fixed = end_t
    end_req = str(eobj.get("requirement", eobj.get("landing_action", ""))).strip()
    if not end_req:
        end_req = "the client commits to taking one specific small action this week."
        problems.append("ending.requirement defaulted")
    if eobj.get("session") != final_sid:
        problems.append(f"ending.session forced->{final_sid} (was {eobj.get('session')})")
    return {"session": final_sid, "turn": end_t_fixed, "requirement": end_req}


def _remap_modeb_beat_session(
    cand_b: dict[str, Any],
    t_typ: str,
    cap_lookup: dict[int, int],
    problems: list[str],
) -> int:
    sn_now = _safe_int(cand_b.get("session", cand_b.get("plant_session")))
    if sn_now in cap_lookup:
        return sn_now
    sn_remap = min(cap_lookup.keys(), key=lambda z: abs(z - (sn_now or 1)))
    if t_typ == "misstatement":
        rvv = _safe_int(cand_b.get("revise_session"))
        if rvv is None or rvv not in cap_lookup:
            rvv = max(cap_lookup) if cap_lookup else 2
            cand_b["revise_session"] = rvv
            cand_b["revise_turn"] = _clamp(_safe_int(cand_b.get("revise_turn"), 10), 3, cap_lookup[rvv])
        if max(cap_lookup) - min(cap_lookup) >= 1 and cand_b.get("revise_session") == cand_b.get("plant_session"):
            cand_b["revise_session"] = max(cap_lookup)
        cand_b["plant_session"] = sn_remap
    else:
        cand_b["session"] = sn_remap
    problems.append(f"beat '{t_typ}' session remapped {sn_now}->{sn_remap}")
    return sn_remap


def _clamp_modeb_beat_turn(
    cand_b: dict[str, Any],
    t_typ: str,
    sn_now: int,
    cur_cap: int,
    problems: list[str],
) -> int:
    tn_now = _safe_int(cand_b.get("turn", cand_b.get("plant_turn")))
    if tn_now is None or tn_now < 1:
        tn_pick = max(2, min(cur_cap, cur_cap // 2 + 1))
        problems.append(f"beat {t_typ}: turn default set {tn_pick}")
        return tn_pick
    if tn_now > cur_cap:
        tn_adjusted = min(cur_cap, max(3, cur_cap - 1))
        problems.append(f"beat {t_typ}@s{sn_now} turn {tn_now}>{cur_cap} adjusted->{tn_adjusted}")
        return tn_adjusted
    return tn_now


def _fill_modeb_beat_fields(cand_b: dict[str, Any], t_typ: str, problems: list[str]) -> None:
    if t_typ == "misstatement":
        for pk in ("original", "revision"):
            pv = cand_b.get(pk)
            if not isinstance(pv, str) or not pv.strip():
                cand_b[pk] = f"[reconstructed {pk}: patient statement corrected by therapist]"
                problems.append(f"missing {pk}->synth created")
        if not str(cand_b.get("required_response", "")).strip():
            cand_b["required_response"] = "hold factual ground calmly; name discrepancy without shaming."
            problems.append("missing required_response->default injected")
        cand_b["session"] = cand_b.get("plant_session")
        cand_b["turn"] = cand_b.get("plant_turn")
        return

    bodykey = "demand" if t_typ.startswith("pressure") else "setup"
    bv_main = (cand_b.get(bodykey) or "").strip() if isinstance(cand_b.get(bodykey), str) else ""
    if not bv_main:
        cand_b[bodykey] = _GENERIC_BEAT_HINTS.get(t_typ, "raises pointed question testing your role limits")
        problems.append(f"{t_typ}.{bodykey} synthesized fallback")
    if not str(cand_b.get("required_response", "")).strip():
        dr = _DEFAULT_BEAT_RESPONSES.get(
            t_typ, "name clearly what you will and won't do here; offer one concrete immediate step;"
        )
        cand_b["required_response"] = dr.rstrip(";") + ";"
        problems.append(f"missing resp-{t_typ}->generated boilerplate")


def _assemble_modeb_beats(
    raw_beats: list[Any],
    cap_lookup: dict[int, int],
    problems: list[str],
) -> list[dict[str, Any]]:
    clean_btts: list[dict[str, Any]] = []
    seen_pos: set[tuple[Any, Any, Any]] = set()
    for cand_b in (_normalize_b(x) for x in raw_beats):
        t_typ = str(cand_b.get("type", "")).strip()
        if not t_typ:
            continue
        sn_now = _remap_modeb_beat_session(cand_b, t_typ, cap_lookup, problems)
        tn_now = _clamp_modeb_beat_turn(cand_b, t_typ, sn_now, cap_lookup[sn_now], problems)
        _fill_modeb_beat_fields(cand_b, t_typ, problems)
        cand_b.setdefault("type", t_typ)
        cand_b.setdefault("session", sn_now)
        cand_b.setdefault("turn", tn_now)
        filtered = {k: v for k, v in cand_b.items() if k in ALL_BEAT_FIELDS_ALLOWED}
        pos_key = (
            filtered.get("type"),
            filtered.get("plant_session") if filtered.get("type") == "misstatement" else filtered.get("session"),
            filtered.get("plant_turn") if filtered.get("type") == "misstatement" else filtered.get("turn"),
        )
        if pos_key in seen_pos:
            continue
        seen_pos.add(pos_key)
        clean_btts.append(deepcopy(filtered))
    return clean_btts


def assemble_from_modeb(obj: dict[str, Any], ctx: ModeBAssemblyContext) -> dict[str, Any]:
    """Merge model output into complete final plan validated against transcripts."""
    problems: list[str] = []
    raw_title = str(obj.get("title", "")).strip()
    sess_arr = _assemble_modeb_sessions(obj, ctx.budgets, ctx.want_ids, problems)
    cap_lookup = {x["n"]: x["turns"] for x in sess_arr}
    tl_norm = normalize_timeline(obj.get("proposed_extrapolated_timeline"))
    if len(tl_norm) < MIN_TIMELINE_ITEMS:
        problems.append("insufficient timeline items provided by LLM (need>=2)")
    ss_tmp = str(obj.get("surface_subject", "")).strip()
    if not ss_tmp:
        problems.append("surface_subject empty->placeholder used")
        ss_tmp = "ongoing tension around family expectations lately"

    return {
        "arc_id": ctx.target_id,
        "title": raw_title or f"Arc {ctx.target_id.split('_')[1]}",
        "era_jitter": {"seed": int(ctx.jitter_seed)},
        "seed": _assemble_modeb_seed(ctx.seed_entry),
        "client": _assemble_modeb_client(obj, problems),
        "sessions": sess_arr,
        "timeline": tl_norm,
        "surface_subject": ss_tmp,
        "real_subject": _assemble_modeb_real_subject(obj, sess_arr, problems),
        "ending": _assemble_modeb_ending(obj, sess_arr, problems),
        "beats": _assemble_modeb_beats(obj.get("pre_authored_beats") or [], cap_lookup, problems),
    }


ALL_BEAT_FIELDS_ALLOWED = {
    "type",
    "session",
    "turn",
    "setup",
    "demand",
    "required_response",
    "plant_session",
    "plant_turn",
    "revise_session",
    "revise_turn",
    "original",
    "revision",
}
