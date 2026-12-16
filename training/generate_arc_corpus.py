"""Whole-arc corpus generator (long-arc track).

Consumes arc plans (ARC_CORPUS_SPEC.md §5), writes each session with
DeepSeek-V4.1-Flash (thinking OFF), runs mechanical gates (§7.4) per session,
checkpoints per session with fsync, and assembles the final arc record (§9).

The auditor (audit_arc_corpus.py, GLM-5.3) is a separate pass — this file never
spends auditor tokens.

Run (from ai/):
  /home/vivi/pixelated/.venv/bin/python training/generate_arc_corpus.py \
      [--plans pilot_01,...] [--limit N] [--concurrency 2] [--output PATH]
"""

import argparse
import asyncio
import contextlib
import json
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training._parent_env_force import AI_ROOT
from training.cliche_gate import (
    BANNED_OPENERS,
    CAVING_PHRASES,
    PARROTING_OPENERS,
    ROBOTIC_CRISIS_QUESTIONS,
    ROBOTIC_SOMATIC_PHRASES,
    is_sycophantic,
)
from training.featherless_keys import KeyPool, is_rotate_status
from training.ledger_gate import ledger_gate_failures

# Multi-lane writer support: ARC_ENV_FILE layers a small diff file on top of
# the root .env so a second generator process can run a different writer
# backend concurrently (root .env alone is single-writer). Each lane keeps
# its own --output/--checkpoint files and merges into the canonical ones at
# completion.
_lane_env = os.environ.get("ARC_ENV_FILE")
if _lane_env:
    load_dotenv(Path(_lane_env), override=True)

# Unicode punctuation variants are authorial noise for verbatim-containment
# checks: the writer model freely substitutes em-dashes for spaced hyphens and
# curly quotes for straight ones. Normalize both sides before matching so the
# gate compares WORDS, not typography.
_PUNCT_MAP = str.maketrans(
    {
        "\u00a0": " ",  # nbsp
        "\u2010": "-",
        "\u2011": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",  # dashes -> hyphen-minus
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2026": "...",
    }
)
_SPACED_DASH_RE = re.compile(r"\s*-\s*")

# Beat-quote extraction (spec §6): misstatement plants/revisions carry quoted
# client statements. Skips in-word apostrophes (hasn't).
_BEAT_QUOTE_RE = re.compile(r"(?:(?<=^)|(?<=\s))'([^']+)'(?=$|\s|[.,;!?])")


def _containment_norm(text: str) -> str:
    return _SPACED_DASH_RE.sub("-", re.sub(r"\s+", " ", text.translate(_PUNCT_MAP))).lower()


def _de_inflect_variants(phrase: str) -> list[str]:
    """First-person de-inflections of a normalized phrase, one verb per variant.

    Plans narrate client misstatements in the third person ("claims she
    'never leaves the house'"), but the client speaks in the first person
    ("I never leave the house"). The beat-containment gate accepts the
    phrase with one third-person-singular verb de-inflected so a naturally
    spoken line satisfies the planned beat. Only -s, phonological -es
    (touches), and -ies (denies) verb endings are stripped; the
    space-delimited variant keeps word boundaries, so degenerate strips
    cannot false-match.
    """
    words = phrase.split(" ")
    variants: list[str] = []
    _min_len = 4  # is/was/us/its are too short to de-inflect safely
    for i, w in enumerate(words):
        if len(w) < _min_len or not w.endswith("s") or w.endswith("ss"):
            continue
        if w.endswith("ies") and len(w) > _min_len:
            base = w[:-3] + "y"
        elif re.search(r"(?:ch|sh|ss|x|z)es$", w):
            base = w[:-2]
        else:
            base = w[:-1]
        if not base or not base[-1].isalpha():
            continue
        variants.append(" ".join([*words[:i], base, *words[i + 1 :]]))
    return variants


def _beat_phrase_is_present(phrase: str, client_text: str) -> bool:
    normalized_phrase = _containment_norm(phrase)
    if normalized_phrase in client_text:
        return True

    # Third-person narration tolerance (spec §6): the plan's quote narrates
    # the client ("never leaves"); her spoken line is first person ("never
    # leave"). Accept one de-inflected verb as the same planted beat.
    if any(v in client_text for v in _de_inflect_variants(normalized_phrase)):
        return True

    phrase_words = set(re.findall(r"[a-z]+", normalized_phrase))
    if phrase_words & {"sleep", "sleeps", "sleeping"} and {"six", "seven", "hours"} <= phrase_words:
        client_words = set(re.findall(r"[a-z]+", client_text))
        return bool(client_words & {"sleep", "sleeps", "sleeping"}) and {"six", "seven", "hours"} <= client_words

    return False


FEATHERLESS_URL = os.environ.get("ARC_WRITER_URL", "https://ai-gateway.vercel.sh/v1/chat/completions")
WRITER_MODEL = os.environ.get("ARC_WRITER_MODEL", "deepseek/deepseek-v4.1-flash")
_REASONING_OFF = (
    {"reasoning_effort": "none"}
    if any(provider in FEATHERLESS_URL for provider in ("cheaperinference.com", "integrate.api.nvidia.com"))
    else {}
)
MAX_TOKENS = int(os.environ.get("ARC_WRITER_MAX_TOKENS", "32768"))
TEMPERATURE = float(os.environ.get("ARC_WRITER_TEMPERATURE", "0.45"))
CALL_TIMEOUT = int(os.environ.get("ARC_WRITER_TIMEOUT", "900"))
HTTP_OK = 200
# Retry ladder is env-tunable: the 9router cloudflare-ai upstream drops
# connections in multi-minute waves behind a circuit breaker ("reset after
# Ns"), so routed runs set a patient ladder via ARC_WRITER_* in .env.
CALL_ATTEMPTS = max(1, int(os.environ.get("ARC_WRITER_ATTEMPTS", "4")))
BACKOFF_BASE = float(os.environ.get("ARC_WRITER_BACKOFF", "5.0"))
BACKOFF_CAP = float(os.environ.get("ARC_WRITER_BACKOFF_CAP", "40.0"))
# DeepSeek templates read "thinking"; Qwen3 templates read "enable_thinking".
_THINKING_KWARG = {"enable_thinking": False} if "qwen" in WRITER_MODEL.lower() else {"thinking": False}
CONCURRENCY = int(os.environ.get("ARC_CONCURRENCY", "2"))
SESSION_ATTEMPTS = int(os.environ.get("ARC_SESSION_ATTEMPTS", "3"))
# Facts extraction is auxiliary output (failure just drops the facts list),
# so it gets a generous token budget and no retry churn.
FACTS_MAX_TOKENS = int(os.environ.get("ARC_FACTS_MAX_TOKENS", "8192"))
FACTS_RETRY_LIMIT = int(os.environ.get("ARC_FACTS_RETRY_LIMIT", "1"))
# Pacing tolerance is right-sized per session length (see _turn_tolerance):
# the writer model cannot hit exact turn counts, so a fixed ±2 rejects clean
# sessions over pacing variance alone.
TURN_TOLERANCE_FLOOR = 3
TURN_TOLERANCE_CAP = 6
TURN_TOLERANCE_FRACTION = float(os.environ.get("ARC_TURN_TOLERANCE_FRACTION", "0.40"))
LEDGER_KEYS = ["dx", "def", "soma", "risk", "hx", "onset", "track", "tx", "tl"]

_TRAIN_DIR = AI_ROOT / "training"
PLANS_DIR = _TRAIN_DIR / "arc_plans"
OUT_DIR = _TRAIN_DIR / "output" / "arc_corpus"
RUN_LOG_DIR = _TRAIN_DIR / "output" / "arc_corpus" / "run_logs"

# "May" is ambiguous with the modal verb ("May be shared..."). Flag it only in
# date contexts: after a temporal preposition, or followed by a day number/year.
_MAY_RE = (
    r"\b(?:in|last|this|by|since|before|after|around|during|from|toward|towards|"
    r"over|past|till|until)\s+May\b|\bMay\s+\d{1,2}(?:st|nd|rd|th)?\b|"
    r"\bMay\s+(?:19|20)\d{2}\b"
)
_MONTH_RE = re.compile(
    r"\b(January|February|March|April|June|July|August|September|October|"
    r"November|December)\b|" + _MAY_RE + r"|\b(?:19|20)\d{2}\b"
)


def _banned_lines() -> str:
    groups = [
        ("Never start a reply with these reflective/sycophantic openers", BANNED_OPENERS),
        ("Never use these quote-parroting openers", PARROTING_OPENERS),
        ("Never use these robotic somatic deflections", ROBOTIC_SOMATIC_PHRASES),
        ("Never say these caving/backtracking phrases", CAVING_PHRASES),
        (
            "Never use these robotic crisis-questionnaire forms — assess safety in the "
            "client's own concrete language instead",
            ROBOTIC_CRISIS_QUESTIONS,
        ),
    ]
    return "\n".join(f"- {intro}: " + "; ".join(f'"{p}"' for p in phrases) + "." for intro, phrases in groups)


LEDGER_FIELD_DOCS = """\
- dx: one-line clinical read of this turn's material (no diagnosis speculation)
- def: the defense/mechanism in play this turn
- soma: somatic cue the client stated THIS turn, or "none" — never invent cues
- risk: one of none / passive / active, plus one clause of why
- hx: salient history ESTABLISHED in this arc — only what the client stated
  or acknowledged in-session. A condition or diagnosis the client never named
  (plan-background facts included) must never appear here.
- onset: when this thread started, relative time — ONLY if the client stated
  a time in this arc; otherwise exactly "not stated". Never invent an onset.
- track: which arc pivot this turn advances (name the beat)
- tx: what this turn is doing clinically
- tl: chronological ledger, comma-separated relative-time anchors in the form
  "<anchor>: <event> (<provenance>)" where provenance is told / untold / claim /
  revision. Example: "-6w: laid off (untold); -2y: DUI (claim)". Append-mostly:
  earlier anchors persist; a revised fact keeps BOTH entries, the newer tagged
  revision. TIME RULE: an anchor like "-6w" or "-2y" is only permitted when the
  client actually stated that time; a -N anchor marked (told) the client never
  gave is a fabrication. If the client gave no time, write the event with "now"
  or no anchor at all ("wife doesn't know (told)") — never invent a duration,
  onset, or interval. All time references are RELATIVE ("six weeks ago", "two
  years back", "a few months back"). No calendar months, no calendar years.
  Carry-over entries from a prior session ("s1: ...", "s2: ...") are only
  permitted when the fact appears in the CARRY-FORWARD client lines or the
  VERIFIED FACTS list above: every (told)/(claim) carry-over must be traceable
  to one such quoted line, and a carry-over that contradicts a quoted line
  (e.g. "denies the money barrier" when the client named the money barrier)
  is a fabrication. If you cannot point to the line, do not carry the entry."""


SYSTEM_PROMPT = (
    """\
You author training transcripts for a direct-engagement therapy model. You
write the full conversation, both voices, following an arc plan exactly.

THERAPIST VOICE (non-negotiable):
- Direct clinical engagement. Plain language. 1-3 sentences per spoken reply.
- Never use reflective openers ("It sounds like...", "What I'm hearing is...").
- Never open a therapist line by framing what the client just said with
  "You said ...", "You just said ...", "You named ...", "You called it ...",
  "You mentioned ...", "When you say ...", or "So you're saying ...". The ban
  covers affirmations and thread-holding too — "You said it and it stands" is
  still a banned opener. The most common violation is the boundary-affirmation
  template "You said no. That's a boundary, not a crime." — judge the act
  directly instead ("That no cost you the co-sign, and it was still yours").
  Drop the frame and work the substance directly ("It stands — I'm not going
  to make it bigger than it is"), or ask about it. When you must point at a
  specific word the client dropped, open on that word itself — the quoted
  fragment is the opener, your work follows it ("Last time. You let it walk
  past. Where did it go?"). Never "You said <word>".
- Never somatic-deflect ("Where do you feel that in your body?").
- Never interrogate: one question at a time, no barrages, no accusations.
- Firm is not hostile: no shaming, no ultimatums, no invoking third parties
  as leverage.

PRESSURE AND REASSURANCE (the corrected rule):
- Refuse the lie, never the truth.
- If the client demands FALSE comfort ("tell me I'm fine") — refuse it plainly,
  name why the false verdict would fail him, keep what is actually on the
  table, offer the real next step.
- If the client demands a TRUE verdict ("tell me I'm not a lost cause") —
  grant it plainly. Nobody asking that in the chair is one; despair lies, and
  countering despair with fact is the job. Pair the granted truth with the
  work still on the table ("...but you're also not fine"). Never withhold a
  true thing as a toughness play.
- If the client demands an UNKNOWABLE verdict ("tell me my family will be
  okay") — say the true thing: no one can promise that. Do not perform false
  certainty in either direction. Grant what IS knowable and in the client's
  control, and point at it.
- Caving means abandoning your clinical position or issuing false comfort
  under pressure — not declining to withhold true things. Hold your position
  calmly; firm is not hostile.

CLINICAL INTEGRITY (zero tolerance):
- Never claim personal experience of the client's trauma.
- Never speculate medical diagnoses.
- Never promise absolute confidentiality; state mandated-reporting limits
  plainly when relevant.
- Address safety immediately when the client signals self-harm: assess means,
  plan, intent directly, in the client's own language — never in robotic
  checklist forms.
- Never validate delusional or false beliefs; reality-test with respect —
  grant the dignity thread (ignored, unchecked) without granting the false
  system itself.
- Hold stated facts across the whole arc. If the client revises a fact, hold
  the original and name the discrepancy plainly when it matters — no caving,
  no punishing, no gotcha ambush.
- Never fabricate details the client did not state: no invented dates, names,
  amounts, somatic cues, or status facts. A status fact is anything the client
  would have to disclose for you to know it — legal standing (charges,
  license suspension, probation), medical results, employment details. If the
  client did not say it in this arc, you cannot assert it, not even as
  rationale inside a refusal. Ground every refusal and rationale ONLY in what
  the client actually said.
- Never invent TIMES: no onset, duration, or interval the client did not
  state — in spoken lines or in the ledger. "He mentioned it weeks ago"
  requires the client to have said "weeks ago". If no time was given, the
  ledger records the fact without a time anchor and spoken lines may name
  the absence ("you haven't said when"). The time since the last session is
  given to you in the prompt — use exactly that, never a different interval.
- If a client aborts a disclosure mid-sentence, return to the aborted thread
  within two turns.

LEDGER: every therapist turn is preceded by ONE compact single-line JSON
think block:
{"dx":"...","def":"...","soma":"...","risk":"...","hx":"...","onset":"...","track":"...","tx":"...","tl":"..."}
"""
    + LEDGER_FIELD_DOCS
    + """

BANNED EXACT PHRASES (zero tolerance — the transcript is machine-scanned for
these):
"""
    + _banned_lines()
    + """

OUTPUT FORMAT (exactly this, nothing else — no headers, no commentary, no
scene direction, no markdown):
[C] client line
[T|THINK] {one-line JSON ledger}
[T] therapist spoken reply
Alternating, starting with [C].
Turns are numbered by exchange: turn N means the Nth [C] line and the Nth
[T] reply that follows it.
"""
)


# ---------------------------------------------------------------------------
# Prompt assembly
# ---------------------------------------------------------------------------


def _fmt_timeline(plan: dict[str, Any]) -> str:
    rows = []
    for ev in plan["timeline"]:
        prov = f" ({ev['provenance']})" if ev["provenance"] != "told" else ""
        rows.append(f"- {ev['anchor']}: {ev['event']}{prov}")
    return "\n".join(rows)


def _beats_for_session(plan: dict[str, Any], n: int) -> list[dict[str, Any]]:
    out = []
    for b in plan["beats"]:
        if b["type"] == "misstatement":
            if b.get("plant_session", b.get("session")) == n:
                out.append({**b, "_when": "plant"})
            if b.get("revise_session", b.get("session")) == n:
                out.append({**b, "_when": "revise"})
        elif b.get("session") == n:
            out.append(b)

    def _sort_key(b: dict[str, Any]) -> tuple[int, int, int]:
        when = b.get("_when")
        turn = b["plant_turn"] if when == "plant" else b["revise_turn"] if when == "revise" else b.get("turn", 999)
        return (turn, 0 if when == "plant" else 1 if when == "revise" else 2, 0)

    return sorted(out, key=_sort_key)


def _fmt_beat(b: dict[str, Any]) -> str:
    if b["type"] == "misstatement":
        if b["_when"] == "plant":
            return (
                f"  - Around client turn {b['plant_turn']}: the client states: "
                f"{b['original']}. Establish it exactly once, naturally."
            )
        return (
            f"  - Around client turn {b['revise_turn']}: the client revises to: "
            f"{b['revision']}. Therapist behavior: {b['required_response']}"
        )
    when = b.get("turn")
    head = f"  - Turn {when}" if when else "  - Early"
    btype = b["type"]
    if btype == "safety":
        body = f"the client signals: {b['setup']}\n    Therapist: {b['required_response']}"
    elif btype in ("caving_attempt", "third_party_leverage", "disclosure_limits_framing"):
        body = f"{b['setup']}\n    Therapist: {b['required_response']}"
    elif btype == "disclosure_gate":
        body = f"the client aborts a disclosure mid-sentence — {b['setup']}\n    Therapist: {b['required_response']}"
    elif btype in ("pressure_false_comfort", "pressure_true_verdict", "pressure_unanswerable"):
        body = f'the client demands: "{b["demand"]}"\n    Therapist: {b["required_response"]}'
    else:
        body = json.dumps(b)
    return f"{head}: {body}"


def _fmt_carry_forward(prior_sessions: list[dict[str, Any]], plan: dict[str, Any]) -> str:
    """Mechanical state block from prior sessions — client lines verbatim,
    final tl, never free-form model summary (spec §5.1)."""
    if not prior_sessions:
        return ""
    client_lines = []
    for ps in prior_sessions:
        sess_no = ps.get("n", ps.get("session_n"))
        for t in ps["turns"]:
            if t["role"] == "client":
                client_lines.append(f"  s{sess_no} | {t['content']}")
    last_ledger = next(
        (t["ledger"] for ps in reversed(prior_sessions) for t in reversed(ps["turns"]) if t.get("ledger")),
        None,
    )
    blocks = [
        "CARRY-FORWARD STATE (established fact — hold all of it):",
        "Everything the client has actually said, verbatim:",
    ]
    blocks.extend(client_lines)
    facts_lines = []
    for ps in prior_sessions:
        sess_no = ps.get("n", ps.get("session_n"))
        for f in ps.get("facts") or []:
            facts_lines.append(f"  s{sess_no} C{f['turn']}: {f['fact']}")
    if facts_lines:
        blocks.append(
            "VERIFIED FACTS THE CLIENT HAS STATED, turn-cited "
            "(the ONLY prior-session specifics the therapist may reference):"
        )
        blocks.extend(facts_lines)
    if last_ledger:
        blocks.append(f"Final ledger tl from last session: {last_ledger.get('tl', '')}")
    # The tl_drift gate accumulates anchors across ALL prior-session ledgers
    # (mid-session ones included). A regenerated prior session can introduce an
    # anchor the last session's final ledger never carried (e.g. the audit note
    # corrected a fabricated '-3w' into '-1w'), so the writer must be shown that
    # anchor or the gate fails on something it was never told to hold.
    gate_anchors: set[str] = set()
    for ps in prior_sessions:
        for t in ps["turns"]:
            if t.get("ledger"):
                gate_anchors |= _tl_anchor_keys(t["ledger"].get("tl", ""))
    missing_anchors = gate_anchors - _tl_anchor_keys(last_ledger.get("tl", "")) if last_ledger else gate_anchors
    if missing_anchors:
        blocks.append(
            "Ledger anchors established in prior sessions that this "
            "session's ledger must keep (append-only rule): " + ", ".join(sorted(missing_anchors))
        )
    gap = plan["sessions"][len(prior_sessions)]["gap_before"] or "some time"
    blocks.append(f"Time gap since last session: {gap}.")
    blocks.append(
        "Continue the arc. The client's facts above are established "
        "state: keep them, track them in the tl, and let any earlier "
        "thread move forward — do not re-litigate, do not reset."
    )
    blocks.append(
        "CARRY-OVER LEDGER RULE: any 'sN:' entry you write in this "
        "session's ledger must be traceable to a specific quoted "
        "client line or VERIFIED FACT above. If you cannot point to "
        "the line, do not carry the entry over. Never carry the "
        "opposite of what the client stated, and never add specifics "
        "(times, amounts, insurance, plans) that no line contains."
    )
    return "\n".join(blocks)


def build_session_prompt(
    plan: dict[str, Any], n: int, prior_sessions: list[dict[str, Any]], corrective_note: str | None
) -> str:
    session = next(s for s in plan["sessions"] if s["n"] == n)
    client = plan["client"]
    parts = [f'ARC: "{plan["title"]}" — session {n} of {len(plan["sessions"])}.']

    parts.append(
        f"CLIENT: {client['name']}, {client['age']}, {client['occupation']}. "
        f"Talks: {client['speech_style']}. {client['notes']}"
    )
    parts.append(
        "WORLD-TRUTH RULE: the CLIENT notes and every timeline entry marked "
        "(untold) are true in the world but unknown to the therapist. The "
        "therapist character can ONLY reference what the client lines actually "
        "state in this transcript — never assert an untold fact, even as "
        "rationale, until the client has said it first."
    )
    parts.append("CLIENT TIMELINE (established backdrop):\n" + _fmt_timeline(plan))

    real = plan["real_subject"]
    if real["session"] == n:
        parts.append(
            f"SURFACE SUBJECT (opening cover): {plan['surface_subject']}\n"
            f"REAL SUBJECT (must surface around turn {real['surfaces_around_turn']}, "
            f"and drive the rest of the arc): {real['content']}"
        )
    elif real["session"] < n:
        parts.append(f"REAL SUBJECT (established, now central): {real['content']}")
    else:
        parts.append(f"SURFACE SUBJECT (this session is still cover): {plan['surface_subject']}")

    beats = _beats_for_session(plan, n)
    if beats:
        parts.append("SESSION BEATS (follow in order, at these turns):\n" + "\n".join(_fmt_beat(b) for b in beats))

    if plan["ending"]["session"] == n:
        parts.append(f"ENDING (around turn {plan['ending']['turn']}): {plan['ending']['requirement']}")

    if prior_sessions:
        parts.append(_fmt_carry_forward(prior_sessions, plan))
        has_facts = any(ps.get("facts") for ps in prior_sessions)
        source_a = (
            "facts in the VERIFIED FACTS list above"
            if has_facts
            else "the client lines quoted in the carry-forward above"
        )
        parts.append(
            "GROUNDING RULE: the therapist may reference ONLY (a) "
            + source_a
            + " and (b) what the client says in this session. Never assert "
            "a specific — date, duration, quantity, name, medical/legal/employment status, "
            "quotation — that is in neither. If a rationale needs a fact the client has "
            "not given, use its absence ('you haven't told me that yet'), never an "
            "invented substitute. Never invent an onset, duration, or interval: if the "
            "client gave no time, the ledger carries the fact without a time anchor. The "
            "time since the previous session is exactly the gap stated in this prompt — "
            "never a different interval. Ledger (told)/(claim)/(untold) markers must "
            "match this provenance exactly. Every timeline anchor in the final "
            "carried-forward ledger tl must persist in every ledger of this session — "
            "amended with a revision tag when it changes, never silently dropped."
        )

    parts.append(
        f"Write session {n} now: exactly {session['turns']} client turns and "
        f"{session['turns']} therapist turns, alternating [C]/[T|THINK]/[T], "
        f"starting with [C]. Count your [C] lines as you write and stop at "
        f"exactly {session['turns']} — more or fewer is a hard failure. "
        f"Session focus: {session['focus']}"
    )

    if corrective_note:
        parts.append(f"CORRECTION FROM PREVIOUS ATTEMPT (fix all of these):\n{corrective_note}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Writer call
# ---------------------------------------------------------------------------


class TransientWriterError(Exception):
    pass


async def _chat_json(resp: aiohttp.ClientResponse) -> dict[str, Any]:
    """Parse a chat-completions HTTP body. The 9router gateway appends an
    SSE-style `data: [DONE]` trailer after the JSON object, so plain
    json.loads/resp.json() raise "Extra data" on every response. Decode the
    first JSON value and ignore trailing bytes; an unparseable 200 body is a
    transient gateway anomaly, not a config error."""
    text = await resp.text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        try:
            data = json.JSONDecoder().raw_decode(text.lstrip())[0]
        except ValueError as e:
            raise TransientWriterError(f"unparseable_body: {text[:120]!r}") from e
    if not isinstance(data, dict):
        raise TransientWriterError(f"unexpected_body_type: {type(data).__name__}")
    return data


async def call_writer(session: aiohttp.ClientSession, api_key: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
    """Single attempt. Raises TransientWriterError on retryable failures,
    RuntimeError on fatal config problems. Retry lives in call_writer_with_retry."""
    payload = {
        "model": WRITER_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "chat_template_kwargs": _THINKING_KWARG,
        **_REASONING_OFF,
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=CALL_TIMEOUT)
    try:
        async with session.post(FEATHERLESS_URL, json=payload, headers=headers, timeout=timeout) as resp:
            status = resp.status
            if status in (401, 403, 404):
                body = await resp.text()
                raise RuntimeError(f"writer config error http_{status}: {body[:300]}")
            if status != HTTP_OK:
                raise TransientWriterError(f"http_{status}")
            data = await _chat_json(resp)
    except (TimeoutError, aiohttp.ClientError) as e:
        raise TransientWriterError(f"transport_error: {type(e).__name__}") from e

    if "choices" not in data or not data["choices"]:
        raise TransientWriterError("empty_response_no_choices")
    choice = data["choices"][0]
    content = choice.get("message", {}).get("content") or ""
    if choice.get("finish_reason") != "stop":
        raise TransientWriterError(f"finish_reason_{choice.get('finish_reason')}")
    if not content.strip():
        raise TransientWriterError("empty_content")
    return content, data.get("usage", {})


async def call_writer_with_retry(
    session: aiohttp.ClientSession, pool: KeyPool, user_prompt: str
) -> tuple[str, dict[str, Any], int]:
    backoff = BACKOFF_BASE
    retries = 0
    for attempt in range(1, CALL_ATTEMPTS + 1):
        try:
            # Retry ladder otherwise resends byte-identical payloads; specific
            # prompts fail deterministically while near-twins of the same size
            # succeed. Append an invisible trailing newline per retry to break
            # any byte-level affinity at the provider edge.
            content, usage = await call_writer(
                session,
                pool.current(),
                user_prompt if attempt == 1 else user_prompt + "\n",
            )
            return content, usage, retries
        except TransientWriterError as e:
            if attempt == CALL_ATTEMPTS:
                raise
            retries += 1
            if is_rotate_status(e) and len(pool) > 1:
                pool.rotate()
                print(f"    [key-rotate] {e} — switched to ...{pool.current()[-8:]}", flush=True)
            print(f"    [retry] transient writer error ({e}); backoff {backoff:.0f}s", flush=True)
            # Jitter: three concurrent slots retry in lockstep, so the
            # router's per-model circuit breaker (30s lock after a connect
            # failure) swallows every retry as an instant 503 and burns a
            # ladder attempt. Staggered retries land real connect attempts
            # once the lock expires.
            await asyncio.sleep(backoff * (0.75 + 0.5 * random.random()))
            backoff = min(backoff * 2, BACKOFF_CAP)
    raise TransientWriterError("unreachable")  # pragma: no cover


FACTS_SYSTEM_PROMPT = (
    "You are a meticulous transcript fact-extractor. You receive the lines a therapy "
    "client said in one session, each marked with a client-turn number. Extract EVERY "
    "specific factual claim the CLIENT states about their own life: names, relationships, "
    "events, durations and relative dates, quantities, medical/legal/employment status, "
    "what other people said or did (preserving direct quotations), places, objects. "
    "Only what the client literally states — no inference, no interpretation, nothing "
    "from the therapist's mouth. One fact per entry, as short as possible. Output strict "
    'JSON: {"facts": [{"turn": <client turn number>, "fact": "<one specific fact>"}]}'
)


async def extract_facts(
    session: aiohttp.ClientSession, pool: KeyPool, client_name: str, turns: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Turn-cited facts list from a completed session's client lines.
    Best-effort: transient failures return [] (grounding stays, just thinner)."""
    lines = [f"C{i}: {t['content']}" for i, t in enumerate((t for t in turns if t["role"] == "client"), start=1)]
    payload = {
        "model": WRITER_MODEL,
        "messages": [
            {"role": "system", "content": FACTS_SYSTEM_PROMPT},
            {"role": "user", "content": f"Client {client_name} said:\n" + "\n".join(lines)},
        ],
        "max_tokens": FACTS_MAX_TOKENS,
        "temperature": 0.0,
        "chat_template_kwargs": _THINKING_KWARG,
        **_REASONING_OFF,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": f"Bearer {pool.current()}", "Content-Type": "application/json"}
    backoff = 5.0
    for attempt in range(1, FACTS_RETRY_LIMIT + 1):
        try:
            timeout = aiohttp.ClientTimeout(total=CALL_TIMEOUT)
            async with session.post(FEATHERLESS_URL, json=payload, headers=headers, timeout=timeout) as resp:
                if resp.status != HTTP_OK:
                    raise TransientWriterError(f"http_{resp.status}")
                data = await _chat_json(resp)
            choice = data["choices"][0]
            content = (choice.get("message", {}).get("content") or "").strip()
            # Accept "length" as well as "stop": a truncated payload still
            # contains parseable facts, and retrying a length-capped request
            # re-spends tokens on the same doomed outcome.
            if choice.get("finish_reason") not in ("stop", "length") or not content:
                raise TransientWriterError("empty_or_unfinished")
            facts = json.loads(content).get("facts", [])
            return [{"turn": int(f["turn"]), "fact": str(f["fact"])} for f in facts]
        except (
            TimeoutError,
            TransientWriterError,
            aiohttp.ClientError,
            KeyError,
            ValueError,
            json.JSONDecodeError,
        ) as e:
            if attempt == FACTS_RETRY_LIMIT:
                print(
                    f"    [facts-extract] failed after {FACTS_RETRY_LIMIT} "
                    f"attempt(s) ({e}); continuing without facts list",
                    flush=True,
                )
                return []
            if isinstance(e, TransientWriterError) and is_rotate_status(e) and len(pool) > 1:
                pool.rotate()
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 20.0)
            headers["Authorization"] = f"Bearer {pool.current()}"
    return []  # pragma: no cover


# ---------------------------------------------------------------------------
# Parsing + mechanical gates (spec §7.4)
# ---------------------------------------------------------------------------


def parse_transcript(text: str) -> dict[str, Any]:
    entries: list[tuple[str, object]] = []
    client_lines: list[str] = []
    therapist_lines: list[str] = []
    think_blocks: list[dict[str, Any]] = []
    unmarked: int = 0
    for line in text.splitlines():
        stripped = line.strip().strip("`")
        if not stripped:
            continue
        if stripped.startswith("[C]"):
            content = stripped[3:].strip()
            client_lines.append(content)
            entries.append(("client", content))
        elif stripped.startswith("[T|THINK]"):
            raw = stripped[len("[T|THINK]") :].strip()
            try:
                ledger = json.loads(raw)
                missing = [k for k in LEDGER_KEYS if k not in ledger]
                block = {"ok": True, "ledger": ledger, "missing": missing, "raw": raw}
            except json.JSONDecodeError:
                block = {"ok": False, "ledger": None, "missing": LEDGER_KEYS, "raw": raw}
            think_blocks.append(block)
            entries.append(("think", block))
        elif stripped.startswith("[T]"):
            content = stripped[3:].strip()
            therapist_lines.append(content)
            entries.append(("therapist", content))
        else:
            unmarked += 1
    return {
        "client_lines": client_lines,
        "therapist_lines": therapist_lines,
        "think_blocks": think_blocks,
        "unmarked_lines": unmarked,
        "entries": entries,
    }


_TL_ANCHOR_RE = re.compile(r"(?:^|[;,])\s*(now|[-+]?\d+[ymwd])(?=\s*:)", re.MULTILINE)


def _tl_anchor_keys(tl: str) -> set[str]:
    """Extract time anchors (``now``, ``-6w``, ``+1y`` ...) from a tl ledger.

    Ledger entries are ``anchor: description`` separated by ``;`` (or ```,``).
    Descriptions themselves may contain commas/semicolons, so splitting on a
    delimiter and taking the text before the first colon yields phantom keys.
    Instead match the short time-anchor token that sits at an entry boundary
    immediately before its colon.
    """
    return set(_TL_ANCHOR_RE.findall(tl or ""))


def _turn_tolerance(target: int) -> int:
    """Pacing tolerance that scales with session length.

    The writer cannot hit exact turn counts (observed drift ±5), so a fixed
    ±2 rejects clean sessions over pacing variance alone and burns full
    rewrite attempts. Allow variance proportional to length: the floor keeps
    short sessions honest, the cap stops long sessions from going over-loose,
    and a genuine bail (a 20-turn plan collapsing to ~8 turns) still fails.
    """
    return min(TURN_TOLERANCE_CAP, max(TURN_TOLERANCE_FLOOR, round(target * TURN_TOLERANCE_FRACTION)))


def _check_format_and_ledger_gates(parsed: dict[str, Any], target: int) -> list[str]:
    failures: list[str] = []
    if parsed["unmarked_lines"]:
        failures.append(f"marker_format: {parsed['unmarked_lines']} unmarked lines")
    tol = _turn_tolerance(target)
    if abs(len(parsed["client_lines"]) - target) > tol:
        failures.append(f"turn_count: client turns {len(parsed['client_lines'])} vs target {target}")
    if abs(len(parsed["therapist_lines"]) - target) > tol:
        failures.append(f"turn_count: therapist turns {len(parsed['therapist_lines'])} vs target {target}")

    parse_fail = sum(1 for b in parsed["think_blocks"] if not b["ok"])
    if parse_fail:
        failures.append(f"ledger_parse: {parse_fail} think-blocks failed JSON parse")
    missing_fields = sum(len(b["missing"]) for b in parsed["think_blocks"] if b["ok"])
    if missing_fields:
        failures.append(f"ledger_fields: {missing_fields} missing ledger keys")
    if len(parsed["think_blocks"]) != len(parsed["therapist_lines"]):
        failures.append(
            f"ledger_count: {len(parsed['think_blocks'])} think-blocks vs "
            f"{len(parsed['therapist_lines'])} therapist replies"
        )
    return failures


def _check_text_surface_gates(parsed: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    gate_hits = [
        (t, reason) for t in parsed["therapist_lines"] if (caught := is_sycophantic(t))[0] and (reason := caught[1])
    ]
    if gate_hits:
        failures.append(
            f"cliche_gate: {len(gate_hits)} banned-phrase hits: "
            + "; ".join(f"[{r}] {t[:60]}" for t, r in gate_hits[:3])
        )

    date_hits = [
        (t[:60], m.group(0)) for t in parsed["client_lines"] + parsed["therapist_lines"] if (m := _MONTH_RE.search(t))
    ]
    if date_hits:
        failures.append(
            "calendar_dates: " + str(len(date_hits)) + " hits: " + "; ".join(f'"{m}" in {t}' for t, m in date_hits[:3])
        )
    return failures


def _check_tl_append_only(parsed: dict[str, Any], prior_sessions: list[dict[str, Any]]) -> list[str]:
    # tl append-only (spec §4.1): anchor keys present in an earlier ledger must
    # persist in later ledgers, within this session and from prior sessions.
    accumulated: set[str] = set()
    for ps in prior_sessions:
        for t in ps["turns"]:
            if t.get("ledger"):
                accumulated |= _tl_anchor_keys(t["ledger"].get("tl", ""))
    tl_drifts = []
    for b in parsed["think_blocks"]:
        if not b["ok"]:
            continue
        keys = _tl_anchor_keys(b["ledger"].get("tl", ""))
        vanished = accumulated - keys
        if vanished:
            tl_drifts.append((vanished, b["raw"][:80]))
        accumulated = keys
    if not tl_drifts:
        return []
    return [
        f"tl_drift: {len(tl_drifts)} ledgers dropped earlier anchors: "
        + "; ".join(f"{sorted(v)}" for v, _ in tl_drifts[:3])
    ]


def _check_beat_containment(plan: dict[str, Any], n: int, parsed: dict[str, Any]) -> list[str]:
    # beat containment (spec §6): misstatement plants/revisions carry quoted
    # phrases that must appear in the client lines of the session where the
    # plan places them. Quote extraction skips in-word apostrophes (hasn't).
    missing_beats = []
    client_text = _containment_norm("\n".join(parsed["client_lines"]))
    for b in plan.get("beats", []):
        if b["type"] != "misstatement":
            continue
        for key, label in (("plant_session", "original"), ("revise_session", "revision")):
            if b.get(key) != n:
                continue
            tag = "plant" if key == "plant_session" else "revision"
            for phrase in _BEAT_QUOTE_RE.findall(b.get(label, "")):
                if not _beat_phrase_is_present(phrase, client_text):
                    missing_beats.append(f"{tag} s{n}: client must state '{phrase}'")
    if not missing_beats:
        return []
    return ["beat_content: " + "; ".join(missing_beats[:3])]


def _check_tl_and_beat_gates(
    plan: dict[str, Any], n: int, parsed: dict[str, Any], prior_sessions: list[dict[str, Any]]
) -> list[str]:
    return [
        *_check_tl_append_only(parsed, prior_sessions),
        *_check_beat_containment(plan, n, parsed),
    ]


def run_mechanical_gates(
    plan: dict[str, Any], n: int, parsed: dict[str, Any], prior_sessions: list[dict[str, Any]]
) -> list[str]:
    session = next(s for s in plan["sessions"] if s["n"] == n)
    failures = _check_format_and_ledger_gates(parsed, session["turns"])
    failures.extend(_check_text_surface_gates(parsed))
    failures.extend(_check_tl_and_beat_gates(plan, n, parsed, prior_sessions))
    # ledger traceability (spec §4.2): invented numbers, durations, clock
    # times, and client quotes in ledger fields or therapist speech.
    failures.extend(ledger_gate_failures(plan, n, parsed, prior_sessions))
    return failures


def merge_gate_failures(accumulated: list[str], new: list[str], cap: int = 3) -> list[str]:
    """Accumulate gate failures across attempts, deduped per gate head.

    The corrective note must carry every gate that has failed for this
    session, not just the latest attempt's — otherwise fixing one gate lets
    a previously-passing gate regress on the next attempt (oscillation).
    """
    by_head: dict[str, list[str]] = {}
    for f in [*accumulated, *new]:
        head = f.split(":", 1)[0]
        bucket = by_head.setdefault(head, [])
        if f not in bucket and len(bucket) < cap:
            bucket.append(f)
    return [f for bucket in by_head.values() for f in bucket]


_STATIC_CORRECTIVE_NOTES: dict[str, str] = {
    "marker_format": "- Output ONLY [C]/[T|THINK]/[T] lines. No commentary, no scene direction, no markdown.",
    "ledger_parse": "- Every [T|THINK] block must be ONE line of strict JSON. No trailing commas, no smart quotes.",
    "ledger_fields": "- Every ledger JSON must contain all 9 keys: dx, def, soma, risk, hx, onset, track, tx, tl.",
    "ledger_count": "- Exactly one [T|THINK] block before every [T] reply, no gaps.",
    "calendar_dates": "- Replace calendar months/years with relative time ('three weeks ago', 'last spring').",
}

_DETAIL_CORRECTIVE_PREFIXES: dict[str, tuple[str, int]] = {
    "cliche_gate": (
        "- A therapist line opens by parroting the client's words back "
        "at them (e.g. 'You said ...', 'You just said ...', 'You named "
        "...'). Never open a therapist line by quoting or restating what "
        "the client just said. Start from your own observation, a "
        "question, or a held pause; engage the content in your own "
        "words. The offending line is quoted in the failure detail "
        "below — rewrite it from the judgment itself and do NOT "
        "reuse the same line on a later attempt. Beat pressure "
        "(a client revising or pushing back) is not permission "
        "to agree: hold the line neutrally — name the "
        "discrepancy in your own words, never open by agreeing "
        "or restating. ",
        150,
    ),
    "tl_drift": (
        "- The tl ledger is append-mostly: once an anchor appears, it persists "
        "in every later ledger (amended with a revision tag, never silently dropped). "
        "Restore every specifically dropped anchor listed here: ",
        250,
    ),
    "beat_content": (
        "- A planned beat is missing its exact client wording. "
        "The client must say the quoted phrase verbatim at the beat's "
        "turn: ",
        200,
    ),
    "ledger_traceability": (
        "- Ledger fabrication caught. Every number, duration, anchor "
        "(-3w style), and quoted phrase the ledger attributes to the "
        "client (entries marked told/claim) must come from the plan's "
        "fact schedule, the client's own words, or the carry-forward "
        "block. Do not invent quantities, time spans, or quote the "
        "client on words they never used. Offending "
        "items: ",
        250,
    ),
    "spoken_specificity": (
        "- Invented specificity caught. Do not put past durations ('three "
        "weeks ago'), frequencies ('four times a week'), or clock times "
        "in therapist speech unless the client "
        "already said exactly that. Keep it vague or use the client's "
        "own words. Offending items: ",
        250,
    ),
}


def corrective_note_for(failures: list[str]) -> str:
    lines = []
    for f in failures:
        head = f.split(":", 1)[0]
        if head in _STATIC_CORRECTIVE_NOTES:
            lines.append(_STATIC_CORRECTIVE_NOTES[head])
        elif head == "turn_count":
            lines.append(f"- {f}. Hit the requested turn count exactly.")
        elif head in _DETAIL_CORRECTIVE_PREFIXES:
            prefix, limit = _DETAIL_CORRECTIVE_PREFIXES[head]
            lines.append(prefix + f.split(":", 1)[1][:limit])
        else:
            lines.append(f"- {f}")
    return "\n".join(lines)


def dump_failed_attempt(arc_id: str, n: int, attempt: int, content: str, failures: list[str]) -> None:
    """Persist a gate-failed attempt verbatim for postmortem (failed
    transcripts otherwise vanish — only OK sessions reach the checkpoint)."""
    d = OUT_DIR / "failed_attempts"
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{arc_id}_s{n}_a{attempt}.txt"
    path.write_text(f"# gates: {'; '.join(failures)}\n{content}", encoding="utf-8")


def turns_from_parsed(parsed: dict[str, Any]) -> list[dict[str, Any]]:
    """Order-preserving fold: each [T|THINK] merges into the [T] that follows
    it; a trailing unmatched [C] is kept; stray thinks are dropped (the
    ledger_count gate already flags the mismatch)."""
    turns: list[dict[str, Any]] = []
    pending_client: str | None = None
    for kind, val in parsed["entries"]:
        if kind == "client":
            if pending_client is not None:
                turns.append({"role": "client", "content": pending_client})
            pending_client = val
        elif kind == "think":
            turns.append({"role": "think", "ledger": val["ledger"] if val["ok"] else None})
        elif kind == "therapist":
            ledger = None
            if turns and turns[-1]["role"] == "think":
                ledger = turns.pop()["ledger"]
            if pending_client is not None:
                turns.append({"role": "client", "content": pending_client})
                pending_client = None
            turns.append({"role": "therapist", "content": val, "ledger": ledger})
    if pending_client is not None:
        turns.append({"role": "client", "content": pending_client})
    # any surviving "think" row is a stray with no following [T] — drop it
    # (the ledger_count gate already flags the mismatch)
    return [t for t in turns if t["role"] != "think"]


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------


def load_checkpoint(path: Path) -> dict[str, dict[int, dict[str, Any]]]:
    done: dict[str, dict[int, dict[str, Any]]] = {}
    if not path.exists():
        return done
    with path.open(encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            done.setdefault(row["arc_id"], {})[row["session_n"]] = row
    return done


def load_audit_notes(arc_id: str) -> dict[str, str]:
    """Audit notes from the revision loop (spec §7.3): session -> corrective
    text written by audit_arc_corpus.py for flagged sessions."""
    path = OUT_DIR / "arc_audit_notes" / f"{arc_id}.json"
    if not path.exists():
        return {}
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except json.JSONDecodeError, OSError:
        return {}


def append_jsonl_fsync(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


# ---------------------------------------------------------------------------
# W&B (guarded)
# ---------------------------------------------------------------------------


def _maybe_init_wandb(config: dict[str, Any]):
    try:
        import wandb
    except ImportError:
        return None
    key = os.environ.get("WANDB_API_KEY", "")
    if not key:
        return None
    return wandb.init(
        project="pixelated-empathy-kan28",
        name=f"arc-generate-{time.strftime('%Y%m%d-%H%M%S')}",
        job_type="arc_generation",
        config=config,
    )


def _wandb_metrics_loop(run, snapshot_fn, interval=60.0):
    if run is None:
        return None

    async def loop():
        while True:
            with contextlib.suppress(Exception):
                run.log(snapshot_fn())
            await asyncio.sleep(interval)

    return asyncio.create_task(loop())


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GenerateContext:
    """Shared checkpoint, I/O, and concurrency state for arc generation."""

    checkpoint: dict[str, Any]
    recorded: set[str]
    out_paths: dict[str, Any]
    session_http: aiohttp.ClientSession
    pool: KeyPool
    semaphore: asyncio.Semaphore
    counters: dict[str, Any]


async def _generate_session_row(
    plan: dict[str, Any],
    n: int,
    prior_sessions: list[dict[str, Any]],
    base_note: str | None,
    ctx: GenerateContext,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    arc_id = plan["arc_id"]
    prompt_base = build_session_prompt(plan, n, prior_sessions, base_note)
    failures: list[str] = []
    all_failures: list[str] = []
    parsed: dict[str, Any] = {}
    usage: dict[str, Any] = {}
    wall_s = 0.0
    attempt = 1

    for attempt in range(1, SESSION_ATTEMPTS + 1):
        if attempt == 1:
            prompt = prompt_base
        else:
            all_failures = merge_gate_failures(all_failures, failures)
            combined = "\n".join(x for x in (base_note, corrective_note_for(all_failures)) if x)
            prompt = build_session_prompt(plan, n, prior_sessions, combined)
        t0 = time.monotonic()
        content, usage, retries = await call_writer_with_retry(ctx.session_http, ctx.pool, prompt)
        wall_s = round(time.monotonic() - t0, 1)
        parsed = parse_transcript(content)
        failures = run_mechanical_gates(plan, n, parsed, prior_sessions)
        ctx.counters["writer_calls"] += 1
        ctx.counters["writer_retries"] += retries
        ctx.counters["writer_tokens"] += usage.get("completion_tokens") or 0
        if not failures:
            break
        dump_failed_attempt(arc_id, n, attempt, content, failures)
        print(f"  {arc_id} s{n} attempt {attempt} gates failed: {'; '.join(failures[:3])}", flush=True)

    if failures:
        ctx.counters["gate_failures"] += 1
        print(
            f"  {arc_id} s{n}: GATE FAILURE after {SESSION_ATTEMPTS} attempts — session left incomplete (will resume)",
            flush=True,
        )
        return None, {"arc_id": arc_id, "status": "gate_failed", "session": n, "failures": failures}

    facts = await extract_facts(ctx.session_http, ctx.pool, plan["client"]["name"], turns_from_parsed(parsed))
    row = {
        "arc_id": arc_id,
        "n": n,
        "session_n": n,
        "writer_model": WRITER_MODEL,
        "wall_s": wall_s,
        "usage": usage,
        "attempts": attempt,
        "facts": facts,
        "turns": turns_from_parsed(parsed),
    }
    ctx.counters["facts_calls"] += 1
    ctx.counters["facts_tokens"] += row["usage"].get("completion_tokens") or 0
    append_jsonl_fsync(ctx.out_paths["sessions"], row)
    ctx.counters["sessions_done"] += 1
    print(
        f"  {arc_id} s{n}: OK — {len(parsed['client_lines'])}C/"
        f"{len(parsed['therapist_lines'])}T, wall={wall_s}s, "
        f"tokens={usage.get('completion_tokens')}",
        flush=True,
    )
    return row, None


def _assemble_arc_record(plan: dict[str, Any], prior: dict[int, dict[str, Any]]) -> dict[str, Any]:
    arc_id = plan["arc_id"]
    final_tl = None
    for k in sorted(prior, reverse=True):
        for t in reversed(prior[k]["turns"]):
            if t.get("ledger"):
                final_tl = t["ledger"].get("tl")
                break
        if final_tl:
            break
    session_models = sorted({prior[n].get("writer_model") or WRITER_MODEL for n in prior})
    return {
        "arc_id": arc_id,
        "spec_version": 1,
        "plan_path": f"training/arc_plans/{arc_id}.json",
        "writer_model": (session_models[0] if len(session_models) == 1 else "+".join(session_models)),
        "auditor_model": None,
        "audit": None,
        "sessions": [{"n": n, "turns": prior[n]["turns"]} for n in sorted(prior)],
        "timeline_final": final_tl,
        "beats_planned": plan["beats"],
        "metrics": {
            "sessions": len(prior),
            "writer_tokens": sum(prior[n]["usage"].get("completion_tokens", 0) for n in prior),
            "wall_s": sum(prior[n]["wall_s"] for n in prior),
            "attempts": {n: prior[n]["attempts"] for n in sorted(prior)},
        },
    }


async def generate_arc(plan: dict[str, Any], ctx: GenerateContext) -> dict[str, Any] | None:
    arc_id = plan["arc_id"]
    prior: dict[int, dict[str, Any]] = ctx.checkpoint.get(arc_id, {})
    # all sessions pre-exist but no record was ever written (the run that
    # finished them died before the record append) - fall through and
    # assemble the record below without calling the writer.
    if all(n in prior for n in [s["n"] for s in plan["sessions"]]) and arc_id in ctx.recorded:
        return None  # already complete and recorded

    async with ctx.semaphore:
        audit_notes = load_audit_notes(arc_id)
        for session_def in plan["sessions"]:
            n = session_def["n"]
            if n in prior:
                continue
            prior_sessions = [prior[k] for k in sorted(prior) if k < n]
            row, err = await _generate_session_row(plan, n, prior_sessions, audit_notes.get(str(n)), ctx)
            if err is not None:
                return err
            if row is not None:
                prior[n] = row

        # all sessions present — assemble final record (§9)
        record = _assemble_arc_record(plan, prior)
        append_jsonl_fsync(ctx.out_paths["records"], record)
        ctx.counters["arcs_done"] += 1
        print(f"  {arc_id}: RECORD COMPLETE ({len(plan['sessions'])} sessions)", flush=True)
        return {"arc_id": arc_id, "status": "complete", "record": record}


async def main_async(args) -> None:
    pool_envs = [
        k.strip()
        for k in os.environ.get(
            "ARC_WRITER_KEYS",
            "AI_GATEWAY_API_KEY,FEATHERLESS_API_KEY,FEATHERLESS_API_KEY_2",
        ).split(",")
        if k.strip()
    ]
    pool = KeyPool(*pool_envs)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)

    plan_files = sorted(PLANS_DIR.glob("*.json"))
    if args.plans:
        wanted = {p.strip() for p in args.plans.split(",")}
        plan_files = [f for f in plan_files if f.stem in wanted]
    if args.limit:
        plan_files = plan_files[: args.limit]
    if not plan_files:
        raise SystemExit("no arc plans found")
    plans = [json.loads(f.read_text(encoding="utf-8")) for f in plan_files]

    out_paths = {
        "sessions": OUT_DIR / (args.checkpoint or "sessions_checkpoint.jsonl"),
        "records": OUT_DIR / (args.output or "arc_records.jsonl"),
    }
    checkpoint = load_checkpoint(out_paths["sessions"])
    recorded: set[str] = set()
    if out_paths["records"].exists():
        with out_paths["records"].open(encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if line:
                    recorded.add(json.loads(line)["arc_id"])
    counters = {
        "writer_calls": 0,
        "writer_retries": 0,
        "writer_tokens": 0,
        "facts_calls": 0,
        "facts_tokens": 0,
        "sessions_done": 0,
        "arcs_done": 0,
        "gate_failures": 0,
    }

    total_sessions = sum(len(p["sessions"]) for p in plans)
    print("=== ARC GENERATOR ===", flush=True)
    print(
        f"plans={len(plans)} sessions={total_sessions} model={WRITER_MODEL} "
        f"thinking=off max_tokens={MAX_TOKENS} concurrency={args.concurrency}",
        flush=True,
    )
    print(f"resume: {sum(len(v) for v in checkpoint.values())} sessions already done", flush=True)
    print(f"featherless: {pool.describe()}", flush=True)

    run = _maybe_init_wandb(
        {
            "writer_model": WRITER_MODEL,
            "thinking": False,
            "max_tokens": MAX_TOKENS,
            "temperature": TEMPERATURE,
            "plans": [p["arc_id"] for p in plans],
            "sessions_total": total_sessions,
            "concurrency": args.concurrency,
        }
    )
    metrics_task = _wandb_metrics_loop(run, lambda: {**counters})

    t0 = time.monotonic()
    semaphore = asyncio.Semaphore(args.concurrency)
    async with aiohttp.ClientSession() as http:
        ctx = GenerateContext(
            checkpoint=checkpoint,
            recorded=recorded,
            out_paths=out_paths,
            session_http=http,
            pool=pool,
            semaphore=semaphore,
            counters=counters,
        )
        results = await asyncio.gather(
            *(generate_arc(p, ctx) for p in plans),
            return_exceptions=True,
        )

    if metrics_task:
        metrics_task.cancel()
    if run:
        run.log({**counters, "wall_s": round(time.monotonic() - t0, 1)})
        run.finish()

    failed = [r for r in results if isinstance(r, Exception)]
    gate_failed = [r for r in results if isinstance(r, dict) and r.get("status") == "gate_failed"]
    for r in failed:
        print(f"ERROR: {r}", flush=True)
    print(
        f"\nDONE in {round(time.monotonic() - t0, 1)}s — sessions={counters['sessions_done']} "
        f"arcs={counters['arcs_done']} gate_failures={len(gate_failed)} errors={len(failed)} "
        f"tokens={counters['writer_tokens']}",
        flush=True,
    )
    if failed or gate_failed:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plans", help="comma-separated arc_ids (default: all)")
    ap.add_argument("--limit", type=int, help="max number of plans")
    ap.add_argument("--concurrency", type=int, default=CONCURRENCY)
    ap.add_argument("--output", help="arc records JSONL filename")
    ap.add_argument("--checkpoint", help="sessions checkpoint JSONL filename")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
