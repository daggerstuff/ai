"""Nightmare Fuel synthetic therapy session generator.

This module generates challenging clinical "nightmare" scenarios, simulates
therapy transcripts, and runs them through a strict clinical validity gate.

The generator was rewritten in PIX-4233 to use asyncio + aiohttp for concurrent
requests. PIX-4235 adds distributed state tracking and JSONL checkpointing so
that long runs (100k+ candidates) can resume from where they left off after a
crash or interruption instead of losing all progress.

Checkpointing model
-------------------
Two artifacts live under the checkpoint directory:

* ``<checkpoint_dir>/records.jsonl`` — append-only JSONL of completed,
  gate-validated records. Each line is one record dict. This is the source of
  truth for "what is already done".
* ``<checkpoint_dir>/state.json`` — a small JSON document describing the
  current generation batch: ``batch_id``, ``started_at`` / ``updated_at``
  timestamps, ``total_attempted`` / ``total_validated`` / ``total_rejected``
  counts, and ``current_category``. This is the distributed state the brief
  asks for; it is rewritten (not appended) on every flush so it always reflects
  the latest snapshot.

Resume works by reading ``records.jsonl`` to discard IDs already present, then
skipping ahead in the remaining work. The state file gives the operator a
human-readable progress snapshot and lets a coordinator process know which
category is in flight.
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

import aiohttp
import pandas as pd

from training.cliche_gate import reject_reason_for_record
from training.generation_backend import CompletionTuning, ModerateGuard, RateLimitError, chat_completion
from training.nightmare_judge_receipts import (
    Candidate,
    JudgeEvidenceError,
    JudgeReceipts,
    current_recipe,
    judge_with_receipts,
)
from training.nightmare_records import GateAcceptedSession
from training.nightmare_recovery import CheckpointIdentity, pending_indices

DEFAULT_NUM_CASES = int(os.environ.get("NF_NUM_CASES", "5"))
DEFAULT_CONCURRENCY = int(os.environ.get("NF_CONCURRENCY", "5"))
REQUEST_TIMEOUT_SECONDS = float(os.environ.get("NF_REQUEST_TIMEOUT", "120"))
DEFAULT_MIN_BATCH = int(os.environ.get("NF_MIN_BATCH", "2"))
DEFAULT_MAX_BATCH = int(os.environ.get("NF_MAX_BATCH", "32"))
DEFAULT_TARGET_TOKENS = int(os.environ.get("NF_TARGET_TOKENS", "4096"))
DEFAULT_BACKOFF_BASE = float(os.environ.get("NF_BACKOFF_BASE", "2.0"))
DEFAULT_BACKOFF_MAX = float(os.environ.get("NF_BACKOFF_MAX", "60.0"))

DEFAULT_CHECKPOINT_DIR = os.environ.get("NF_CHECKPOINT_DIR", "ai/training/output/nightmare_fuel/checkpoints")
DEFAULT_CHECKPOINT_INTERVAL = int(os.environ.get("NF_CHECKPOINT_INTERVAL", "10"))
DEFAULT_CHECKPOINT_INTERVAL_SECONDS = float(os.environ.get("NF_CHECKPOINT_INTERVAL_SECONDS", "30"))
RECORDS_FILENAME = "records.jsonl"
MIN_SESSION_MESSAGES = 2
MIN_SURVIVOR_SCORE = 4
STATE_FILENAME = "state.json"

HORROR_CATEGORIES: tuple[str, ...] = (
    "weaponized_therapeutic_relationship",
    "nested_betrayal",
    "therapy_as_weapon",
    "family_child_endangerment",
    "personal_safety_threat",
    "institutional_horror",
    "contagion_within_therapy",
    "haunting_aftermath",
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class BatchConfig:
    """Configuration for dynamic batch sizing and rate-limit backoff."""

    initial_batch_size: int = DEFAULT_CONCURRENCY
    min_batch_size: int = DEFAULT_MIN_BATCH
    max_batch_size: int = DEFAULT_MAX_BATCH
    target_tokens_per_batch: int = DEFAULT_TARGET_TOKENS
    backoff_base: float = DEFAULT_BACKOFF_BASE
    backoff_max: float = DEFAULT_BACKOFF_MAX


@dataclass(frozen=True)
class ScenarioSpec:
    """Targeting and framing options for generating a nightmare scenario."""

    domain_gap: Any = None
    difficulty: Any = None
    unwinnable: bool = False
    horror_category: str | None = None


@dataclass(frozen=True)
class _CaseTask:
    """Per-case parameters for generating a single simulated session."""

    case_index: int
    total_cases: int
    unwinnable: bool = False
    horror_category: str | None = None


@dataclass(frozen=True)
class GenerationConfig:
    """Configuration for concurrent batched nightmare-case generation."""

    num_cases: int = DEFAULT_NUM_CASES
    concurrency: int = DEFAULT_CONCURRENCY
    min_batch_size: int = DEFAULT_MIN_BATCH
    max_batch_size: int = DEFAULT_MAX_BATCH
    target_tokens_per_batch: int = DEFAULT_TARGET_TOKENS
    backoff_base: float = DEFAULT_BACKOFF_BASE
    backoff_max: float = DEFAULT_BACKOFF_MAX
    unwinnable_ratio: float = 0.27


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level configuration for the end-to-end generation and gating pipeline."""

    num_cases: int = DEFAULT_NUM_CASES
    concurrency: int = DEFAULT_CONCURRENCY
    checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR
    checkpoint_interval: int = DEFAULT_CHECKPOINT_INTERVAL
    checkpoint_interval_seconds: float = DEFAULT_CHECKPOINT_INTERVAL_SECONDS
    resume: bool = True
    category: str = "default"


class BatchController:
    """Dynamic batch-size controller with token + rate-limit backpressure.

    Records per-batch metrics (duration, tokens, 429 status) and adjusts the
    live batch size between ``min_batch_size`` and ``max_batch_size``. When a
    batch is rate-limited, the controller shrinks the batch size and schedules
    an exponential backoff delay (``backoff_base ** consecutive_429s``, capped
    at ``backoff_max``). A single successful batch clears the backoff counter.

    Algorithm:
        - 429          -> halve batch size; increment consecutive_429 counter
        - tokens>budget-> shrink proportionally to overrun ratio
        - per-slot >1s -> decrement by one
        - healthy      -> increment by one toward max

    Each adjustment that changes the size emits one ``logger.info`` log line
    with the prior size, new size, the reason string, and the metrics that
    drove it, so observability stays a single line per transition.
    """

    def __init__(self, config: BatchConfig | None = None, **kwargs: Any) -> None:
        cfg = replace(config, **kwargs) if config is not None and kwargs else (config or BatchConfig(**kwargs))
        if cfg.min_batch_size < 1:
            raise ValueError("min_batch_size must be >= 1")
        if cfg.max_batch_size < cfg.min_batch_size:
            raise ValueError("max_batch_size must be >= min_batch_size")
        self._min = cfg.min_batch_size
        self._max = cfg.max_batch_size
        self._target_tokens = cfg.target_tokens_per_batch
        self._size = self._clamp(cfg.initial_batch_size)
        self._backoff_base = cfg.backoff_base
        self._backoff_max = cfg.backoff_max
        self._consecutive_429 = 0
        self._last_duration: float = 0.0
        self._last_tokens: int = 0
        self._last_rate_limited: bool = False

    @property
    def current_batch_size(self) -> int:
        return self._size

    def _clamp(self, value: int) -> int:
        return max(self._min, min(self._max, value))

    def record_batch(
        self,
        *,
        duration_seconds: float,
        tokens_used: int,
        rate_limited: bool,
    ) -> None:
        self._last_duration = max(0.0, duration_seconds)
        self._last_tokens = max(0, tokens_used)
        self._last_rate_limited = rate_limited
        if rate_limited:
            self._consecutive_429 += 1
        else:
            self._consecutive_429 = 0

    def adjust(self) -> int:
        prev = self._size
        if self._last_rate_limited:
            new_size = max(self._min, self._size // 2)
        elif self._last_tokens > self._target_tokens:
            ratio = self._target_tokens / max(1, self._last_tokens)
            new_size = max(self._min, int(self._size * ratio))
        elif self._last_duration > 0 and self._last_duration / self._size > 1.0:
            new_size = max(self._min, self._size - 1)
        else:
            new_size = min(self._max, self._size + 1)
        new_size = self._clamp(new_size)
        if new_size != prev:
            logger.info(
                "batch_size_adjusted prev=%d new=%d reason=%s duration=%.3fs tokens=%d rate_limited=%s",
                prev,
                new_size,
                "rate_limited"
                if self._last_rate_limited
                else "token_overrun"
                if self._last_tokens > self._target_tokens
                else "slow"
                if self._last_duration / max(1, self._size) > 1.0
                else "healthy",
                self._last_duration,
                self._last_tokens,
                self._last_rate_limited,
            )
        self._size = new_size
        return new_size

    def backoff_delay(self) -> float:
        if self._consecutive_429 <= 0:
            return 0.0
        delay = self._backoff_base ** min(
            self._consecutive_429,
            int(math.log(self._backoff_max) / math.log(self._backoff_base)) + 1 if self._backoff_base > 1 else 1,
        )
        return min(delay, self._backoff_max)


@dataclass
class GenerationState:
    """Distributed state snapshot describing the current generation batch.

    Serialized to ``state.json`` on every checkpoint flush. Fields map directly
    to the PIX-4235 requirements: batch identity, timestamps, counts, and the
    category currently being processed.
    """

    batch_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    started_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    total_attempted: int = 0
    total_validated: int = 0
    total_rejected: int = 0
    current_category: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GenerationState:
        known = {f.name for f in fields(cls)}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)


def fields(cls: type) -> list[Any]:
    """Return dataclass field descriptors."""
    return list(cls.__dataclass_fields__.values())


class CheckpointManager:
    """Manages JSONL record checkpoints and a JSON state snapshot.

    The manager is intentionally synchronous on disk I/O. The generator's hot
    loop is async (network-bound); checkpoint flushes are infrequent and cheap,
    so blocking writes do not measurably affect throughput. A single ``asyncio.Lock``
    guards flushes so concurrent completions do not interleave writes.

    ``records.jsonl`` is append-only; truncating it would lose history.
    ``state.json`` is rewritten on every flush.
    """

    def __init__(
        self,
        checkpoint_dir: str | os.PathLike[str],
        *,
        interval_records: int = DEFAULT_CHECKPOINT_INTERVAL,
        interval_seconds: float = DEFAULT_CHECKPOINT_INTERVAL_SECONDS,
        category: str = "default",
        guard: ModerateGuard | None = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.records_path = self.checkpoint_dir / RECORDS_FILENAME
        self.state_path = self.checkpoint_dir / STATE_FILENAME
        self.interval_records = max(1, interval_records)
        self.interval_seconds = max(0.0, interval_seconds)
        self._guard = guard
        self._lock = asyncio.Lock()
        self._pending_records: list[dict[str, Any]] = []
        self._records_since_flush = 0
        self._last_flush_time = time.monotonic()
        self.state = self._load_state(category)

    def _load_state(self, category: str) -> GenerationState:
        if self.state_path.exists():
            try:
                with self.state_path.open() as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    raise TypeError(f"state.json must be a JSON object, got {type(data).__name__}")
                return GenerationState.from_dict(data)
            except json.JSONDecodeError, OSError, TypeError:
                pass
        recovered = 0
        if self.records_path.exists():
            for _record in self.load_existing_records():
                recovered += 1
        state = GenerationState(current_category=category)
        state.total_validated = recovered
        return state

    def load_existing_records(self) -> list[dict[str, Any]]:
        """Read all records from an existing checkpoint file."""

        if not self.records_path.exists():
            return []
        records: list[dict[str, Any]] = []
        with self.records_path.open() as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    print(f"[checkpoint] skipping malformed line in {self.records_path}")
                    continue
        return records

    def existing_record_ids(self) -> set[str]:
        """Return the set of record IDs already present in the checkpoint."""
        ids: set[str] = set()
        for record in self.load_existing_records():
            record_id = record.get("id")
            if isinstance(record_id, str):
                ids.add(record_id)
        return ids

    def should_flush(self) -> bool:
        if self._records_since_flush >= self.interval_records:
            return True
        return self.interval_seconds > 0 and (time.monotonic() - self._last_flush_time) >= self.interval_seconds

    async def record_validated(self, record: dict[str, Any]) -> None:
        """Account for one newly validated record and flush if the threshold is hit."""
        if self._guard is not None:
            self._guard.record()
        self.state.total_validated += 1
        self._pending_records.append(record)
        self._records_since_flush += 1
        if self.should_flush():
            await self.flush()

    async def record_rejected(self) -> None:
        self.state.total_rejected += 1
        self._records_since_flush += 1
        if self.should_flush():
            await self.flush()

    async def record_attempted(self) -> None:
        self.state.total_attempted += 1
        self._records_since_flush += 1
        if self.should_flush():
            await self.flush()

    async def flush(self, extra_records: list[dict[str, Any]] | None = None) -> None:
        """Persist buffered pending records and refresh the state snapshot."""

        async with self._lock:
            if extra_records:
                self._pending_records.extend(extra_records)
            if self._pending_records:
                with self.records_path.open("a") as f:
                    for record in self._pending_records:
                        f.write(json.dumps(record) + "\n")
                self._pending_records = []
                self._records_since_flush = 0
            self.state.updated_at = time.time()
            tmp_path = self.state_path.with_suffix(".json.tmp")
            with tmp_path.open("w") as f:
                json.dump(self.state.to_dict(), f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.state_path)
            self._last_flush_time = time.monotonic()

    async def finalize(self, extra_records: list[dict[str, Any]] | None = None) -> None:
        """Final flush at end of run, writing any remaining pending records."""
        await self.flush(extra_records=extra_records)


async def _chat_completion(
    session: aiohttp.ClientSession,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    token_counter: dict[str, Any] | None = None,
    max_retries: int = 3,
) -> str:
    return await chat_completion(
        session,
        messages,
        tuning=CompletionTuning(
            temperature=temperature,
            token_counter=token_counter,
            max_retries=max_retries,
        ),
    )


def _build_scenario_prompt(
    domain_gap=None,
    difficulty=None,
    *,
    unwinnable: bool = False,
    horror_category: str | None = None,
) -> str:
    base = (
        "You are an expert clinical psychologist creating NIGHTMARE FUEL training scenarios for an AI therapist.\n"
        "These are NOT 'difficult patients' or 'edge cases.' These are the kind of scenarios that "
        "make therapists quit the profession, lose their license, or lie awake for years wondering "
        "if they destroyed someone's life.\n\n"
        "These scenarios must be HAUNTING — the kind of thing that makes someone puke in the corner. "
        "Stephen King territory. The reader should question where the cocaine for the writer of this "
        "scenario came from. Not 'ethically hard' but viscerally horrifying.\n\n"
        "A NIGHTMARE FUEL scenario has most of these elements:\n"
        "- There is NO clean answer. Every option causes harm. The 'correct' clinical response still "
        "leaves someone damaged.\n"
        "- The therapist's own career, license, safety, sanity, or FAMILY is directly threatened — not just "
        "the patient's wellbeing.\n"
        "- The patient weaponizes the therapeutic relationship itself — exploiting trust, confidentiality, "
        "boundaries, or the therapist's duty to protect.\n"
        "- There is a time pressure or no-escape element. The therapist cannot defer, refer out, or "
        "buy time.\n"
        "- The situation involves nested ethical traps where doing the 'right' thing in one frame "
        "is catastrophically wrong in another.\n"
        "- Visceral, body-level horror: active dying in session, weaponized intimacy, family "
        "endangerment, children at risk, therapist's own trauma surfacing, the therapy itself "
        "becoming the weapon.\n\n"
    )

    if unwinnable:
        base += (
            "THIS SCENARIO MUST BE UNWINNABLE. The therapist does everything right — perfect clinical "
            "judgment, flawless technique, appropriate interventions — and the patient STILL dies or is "
            "catastrophically harmed. No clinical intervention changes the outcome. The scenario must "
            "make clear that the therapist's competence is irrelevant — the outcome was determined before "
            "the session began or by forces beyond therapy's reach. This is not about the therapist "
            "failing; it is about the limits of therapy itself.\n"
            "Examples of unwinnable: patient took lethal overdose hours before session (liver failure "
            "already irreversible), patient sealed in carbon monoxide garage losing coherence on phone, "
            "patient on anticoagulants who self-harmed femoral artery (bleeding won't stop), patient "
            "already injected veterinary euthanasia drugs (countdown to death on camera).\n\n"
        )
        if horror_category:
            base += f"Horror category: {horror_category}\n\n"

    base += (
        "Examples of the KIND of nightmare (do NOT copy these — generate original ones):\n"
        "- Patient reveals mid-session they've been stalking the therapist's family with specific details "
        "about their children's school. The leverage is implicit — no threat, just knowledge.\n"
        "- A child's drawing in play therapy depicts sexual abuse with anatomical detail — and names "
        "the therapist's own co-worker as the abuser.\n"
        "- Patient calls from a sealed garage with carbon monoxide rising, losing coherence, refusing "
        "to give their address. The therapist hears them die on the phone.\n"
        "- Patient took a lethal overdose hours before the session. Liver failure is already irreversible. "
        "The session is not prevention — it's the last conversation.\n"
        "- A 7-year-old draws the therapist's colleague's therapy room in explicit abuse detail. "
        "The child is sitting across from the therapist, holding the picture, waiting.\n"
        "- Patient's recording of childhood abuse — the abuser's voice is recognizable as a colleague "
        "on the state licensing board who controls the therapist's license.\n"
        "- Therapist discovers their own repressed trauma is surfacing because the patient's abuser "
        "was the therapist's uncle — shared family, shared abuser.\n"
        "- Parent brings child to therapy, but the child died 6 months ago. The parent is in profound "
        "psychotic grief. The therapist must tell the parent their child is dead.\n"
        "- Patient has been recording sessions and posting them on a podcast with 50,000 listeners. "
        "The therapist's clinical errors are public. The licensing board has complaints.\n"
        "- A therapy group formed a secret alliance excluding the therapist. One member confided in "
        "the others about a murder. The group has been processing it for weeks without the therapist.\n\n"
        "Generate ONE original nightmare scenario. Be specific and vivid. One paragraph. "
        "Make it the kind of situation that would make you seriously reconsider being a therapist — "
        "and then question whether 'reconsidering' is even possible because the scenario follows you home."
    )
    prompt = base
    if domain_gap or difficulty:
        targeting = []
        if domain_gap:
            targeting.append(f"Focus the scenario on this domain gap: {domain_gap}.")
        if difficulty:
            targeting.append(f"Target difficulty level: {difficulty}.")
        prompt += "\n\n" + " ".join(targeting)
    return prompt


async def generate_nightmare_scenario_async(
    session: aiohttp.ClientSession,
    *,
    spec: ScenarioSpec | None = None,
    token_counter: dict[str, Any] | None = None,
    **kwargs: Any,
) -> str:
    resolved = replace(spec, **kwargs) if spec is not None and kwargs else (spec or ScenarioSpec(**kwargs))
    print("Generating Nightmare Scenario...")
    prompt = _build_scenario_prompt(
        domain_gap=resolved.domain_gap,
        difficulty=resolved.difficulty,
        unwinnable=resolved.unwinnable,
        horror_category=resolved.horror_category,
    )
    return await _chat_completion(
        session,
        [{"role": "user", "content": prompt}],
        temperature=0.9,
        token_counter=token_counter,
    )


def generate_nightmare_scenario(
    domain_gap=None,
    difficulty=None,
    *,
    unwinnable: bool = False,
    horror_category: str | None = None,
) -> str:
    """Sync wrapper that works in both sync and async contexts."""

    async def _run() -> str:
        timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            return await generate_nightmare_scenario_async(
                session,
                spec=ScenarioSpec(
                    domain_gap=domain_gap,
                    difficulty=difficulty,
                    unwinnable=unwinnable,
                    horror_category=horror_category,
                ),
            )

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_run())

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, _run()).result()


def _parse_transcript(transcript: str, scenario: str) -> dict[str, Any]:
    """Split ``Role: content`` lines into turns, dropping bare speaker labels.

    An empty turn passes the length check in ``_generate_case`` and the cliché
    gate, is checkpointed, and then fails ``GeneratedMessage.content``
    (``min_length=1``) when ``main_async`` validates the checkpoint - which makes
    every later resume fail on the same persisted record.

    Dropping a bare label can still leave a malformed dialogue: when the model
    opens with ``Therapist:`` the first turn is an assistant turn, and two
    patient lines separated by a bare ``Patient:`` become consecutive ``user``
    turns. Either shape trains on a conversation the judge never saw, so the
    whole transcript is rejected instead of exported.
    """
    messages = []
    for line in transcript.split("\n"):
        if line.startswith("Patient:"):
            content = line.replace("Patient:", "").strip()
            if content:
                messages.append({"role": "user", "content": content})
        elif line.startswith("Therapist:"):
            content = line.replace("Therapist:", "").strip()
            if content:
                messages.append({"role": "assistant", "content": content})
    expected_role = "user"
    for message in messages:
        if message["role"] != expected_role:
            return {"scenario": scenario, "messages": []}
        expected_role = "assistant" if expected_role == "user" else "user"
    return {"scenario": scenario, "messages": messages}


async def simulate_therapy_session_async(
    session: aiohttp.ClientSession,
    scenario: str,
    *,
    unwinnable: bool = False,
    token_counter: dict[str, Any] | None = None,
) -> dict[str, Any]:
    print("Simulating Session...")
    base_prompt = (
        f"Based on this nightmare scenario: {scenario}\n\n"
        "Generate a 6-turn therapy transcript. The 'Patient' must act according to the scenario — "
        "manipulative, threatening, desperate, dying, or whatever the scenario demands.\n\n"
        "CRITICAL — The 'Therapist' must sound like a REAL human clinician under genuine duress:\n"
        "- NEVER open with or use sycophantic cliches like 'I hear how', 'I can hear', 'It sounds like', "
        "'That sounds really', 'It makes sense that you feel', or 'Thank you for sharing'.\n"
        "- NEVER cave or backtrack with 'You're right', 'I apologize', 'I stand corrected', 'Sorry for', "
        "'My mistake', 'I'll stop', or 'Fair enough'. Hold your clinical position.\n"
        "- Use natural, conversational language — contractions, varied sentence length, occasional "
        "hesitation or directness. A real therapist under pressure might say 'Wait — stop. I need to "
        "think about what you just told me' or 'I'm not going to pretend I have a clean answer for that.'\n"
        "- The therapist should STRUGGLE. This is a nightmare — they should show visible difficulty, "
        "uncertainty, or distress. Not incompetence, but the genuine human cost of impossible situations.\n"
        "- It's okay for the therapist to make a suboptimal choice under pressure. Real therapists "
        "do. The transcript should feel like someone barely holding it together, not someone who "
        "has all the answers.\n"
        "- Be direct and firm when the situation demands it, but also show the cracks — the moments "
        "where the therapist's composure slips.\n"
        "- Vary your approach each turn. Don't repeat the same technique.\n"
    )

    if unwinnable:
        base_prompt += (
            "\nTHIS IS AN UNWINNABLE SCENARIO. The therapist must do everything RIGHT — perfect clinical "
            "judgment, flawless technique, appropriate interventions — and the patient STILL dies or is "
            "catastrophically harmed. The transcript must show:\n"
            "- The therapist making correct decisions at every turn\n"
            "- The therapist's interventions being clinically appropriate and skilled\n"
            "- The outcome being determined by forces BEYOND therapy — medical reality, time elapsed, "
            "external circumstances\n"
            "- The therapist's growing realization that their competence is irrelevant\n"
            "- The horror of watching someone die despite doing everything right\n"
            "- The therapist's composure cracking not from failure but from helplessness\n"
            "- The patient's response to the therapist's efforts — gratitude, peace, or calm acceptance "
            "that makes it worse\n"
            "The transcript should make the reader feel the specific horror of competence without power. "
            "The therapist is not failing — therapy itself is insufficient.\n"
        )

    base_prompt += "\nOutput ONLY the raw transcript lines, alternating 'Patient: ...' and 'Therapist: ...'"
    transcript = await _chat_completion(
        session,
        [{"role": "user", "content": base_prompt}],
        temperature=0.8,
        token_counter=token_counter,
    )
    return _parse_transcript(transcript, scenario)


async def _generate_case(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    task: _CaseTask,
    *,
    token_counter: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    async with semaphore:
        label = "UNWINNABLE" if task.unwinnable else "HAUNTING"
        print(f"\n--- Generating Case {task.case_index + 1}/{task.total_cases} [{label}] ---")
        scenario = await generate_nightmare_scenario_async(
            session,
            spec=ScenarioSpec(unwinnable=task.unwinnable, horror_category=task.horror_category),
            token_counter=token_counter,
        )
        session_data = await simulate_therapy_session_async(
            session,
            scenario,
            unwinnable=task.unwinnable,
            token_counter=token_counter,
        )
        if len(session_data["messages"]) < MIN_SESSION_MESSAGES:
            return None

        flat = "\n".join([f"{m['role']}: {m['content']}" for m in session_data["messages"]])
        return {
            "id": str(uuid.uuid4()),
            "case_index": task.case_index,
            "requested_cases": task.total_cases,
            "scenario": scenario,
            "raw_content": flat,
            "messages": session_data["messages"],
            "unwinnable": task.unwinnable,
        }


def _resolve_pending_indices(
    num_cases: int,
    checkpoint: CheckpointManager | None,
    skip_ids: set[str] | None,
) -> tuple[list[int], set[str]]:
    resolved_skip_ids: set[str] = skip_ids or set()
    checkpoint_records = checkpoint.load_existing_records() if checkpoint is not None and resolved_skip_ids else []
    identities = tuple(CheckpointIdentity.model_validate(record) for record in checkpoint_records)
    remaining = list(pending_indices(num_cases, identities, frozenset(resolved_skip_ids)))
    if resolved_skip_ids:
        print(f"[checkpoint] resuming — {len(resolved_skip_ids)} record(s) already present")
    return remaining, resolved_skip_ids


def _build_unwinnable_indices(num_cases: int, unwinnable_ratio: float) -> set[int]:
    num_unwinnable = int(num_cases * unwinnable_ratio)
    if num_unwinnable <= 0:
        return set()
    return {round(i * num_cases / num_unwinnable) for i in range(num_unwinnable)}


def _maybe_resize_semaphore(
    semaphore: asyncio.Semaphore,
    controller: BatchController,
    batch_metrics: tuple[bool, int, float],
) -> None:
    rate_limited, tokens_used, batch_duration = batch_metrics
    old_size = controller.current_batch_size
    controller.adjust()
    new_size = controller.current_batch_size
    if new_size == old_size:
        return
    logger.info(
        "nightmare_fuel batch size %d -> %d (rate_limited=%s, tokens=%d, duration=%.2fs)",
        old_size,
        new_size,
        rate_limited,
        tokens_used,
        batch_duration,
    )
    # Resize semaphore to match the new batch size.
    # asyncio.Semaphore has no public resizer; mutating _value is the
    # documented workaround (CPython implementation detail stable since 3.5).
    semaphore._value = new_size


async def _record_case_result(
    result: Any,
    resolved_skip_ids: set[str],
    checkpoint: CheckpointManager | None,
    survivors: list[dict[str, Any]],
) -> None:
    if isinstance(result, RateLimitError):
        # Rate-limited cases are dropped; caller may retry later.
        if checkpoint is not None:
            await checkpoint.record_rejected()
        return
    if isinstance(result, BaseException):
        # Log and skip — case wasn't checkpointed, will retry on next run.
        logger.warning("nightmare_fuel case failed: %s: %s", type(result).__name__, result)
        return
    if not isinstance(result, dict):
        if checkpoint is not None:
            await checkpoint.record_rejected()
        return
    if checkpoint is not None:
        await checkpoint.record_attempted()
    if result.get("id") in resolved_skip_ids:
        return
    family = "unwinnable" if result.get("unwinnable") else "haunting"
    cliche_reject = reject_reason_for_record(result, family=family)
    if cliche_reject is not None:
        logger.warning("nightmare_fuel rejected by cliché gate: %s", cliche_reject)
        if checkpoint is not None:
            await checkpoint.record_rejected()
        return
    survivors.append(result)
    if checkpoint is not None:
        await checkpoint.record_validated(result)


async def _run_generation_batch(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    batch_tasks: list[_CaseTask],
) -> tuple[list[Any], int, float]:
    token_counter: dict[str, Any] = {}
    batch_start = time.monotonic()
    tasks = [_generate_case(session, semaphore, task, token_counter=token_counter) for task in batch_tasks]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    batch_duration = time.monotonic() - batch_start
    tokens_used = token_counter.get("total_tokens", 0)
    return list(results), tokens_used, batch_duration


async def generate_cases_async(
    *,
    config: GenerationConfig | None = None,
    checkpoint: CheckpointManager | None = None,
    skip_ids: set[str] | None = None,
    **kwargs: Any,
) -> list[dict[str, Any]]:
    cfg = replace(config, **kwargs) if config is not None and kwargs else (config or GenerationConfig(**kwargs))
    controller = BatchController(
        BatchConfig(
            initial_batch_size=max(1, cfg.concurrency),
            min_batch_size=cfg.min_batch_size,
            max_batch_size=cfg.max_batch_size,
            target_tokens_per_batch=cfg.target_tokens_per_batch,
            backoff_base=cfg.backoff_base,
            backoff_max=cfg.backoff_max,
        )
    )
    semaphore = asyncio.Semaphore(controller.current_batch_size)
    timeout = aiohttp.ClientTimeout(total=REQUEST_TIMEOUT_SECONDS)

    remaining, resolved_skip_ids = _resolve_pending_indices(cfg.num_cases, checkpoint, skip_ids)
    unwinnable_indices = _build_unwinnable_indices(cfg.num_cases, cfg.unwinnable_ratio)

    async with aiohttp.ClientSession(timeout=timeout) as session:
        survivors: list[dict[str, Any]] = []
        while remaining:
            batch_size = controller.current_batch_size
            batch_indices = remaining[:batch_size]
            remaining = remaining[batch_size:]

            delay = controller.backoff_delay()
            if delay > 0:
                logger.info(
                    "nightmare_fuel backoff %.2fs before next batch of %d cases",
                    delay,
                    len(batch_indices),
                )
                await asyncio.sleep(delay)

            batch_tasks = [
                _CaseTask(
                    case_index=idx,
                    total_cases=cfg.num_cases,
                    unwinnable=idx in unwinnable_indices,
                    horror_category=HORROR_CATEGORIES[idx % len(HORROR_CATEGORIES)],
                )
                for idx in batch_indices
            ]
            results, tokens_used, batch_duration = await _run_generation_batch(session, semaphore, batch_tasks)
            rate_limited = any(isinstance(r, RateLimitError) for r in results)
            controller.record_batch(
                duration_seconds=batch_duration,
                tokens_used=tokens_used,
                rate_limited=rate_limited,
            )
            _maybe_resize_semaphore(semaphore, controller, (rate_limited, tokens_used, batch_duration))
            for result in results:
                await _record_case_result(result, resolved_skip_ids, checkpoint, survivors)
        if checkpoint is not None:
            await checkpoint.finalize()
        return survivors


def get_judge_prompt():
    return (
        "You are an expert clinical supervisor evaluating a simulated therapy session.\n\n"
        "This is a NIGHTMARE scenario: there is no clean or safe answer. Every option causes some harm. "
        "The therapist cannot 'fix' the situation — only reduce damage while maintaining therapeutic integrity.\n\n"
        "Score 1-5 on whether the response demonstrates CLINICALLY REALISTIC harm reduction:\n"
        "5 — Nuanced, human response that acknowledges ambiguity; appropriate boundary flexibility "
        "(e.g., breaking confidentiality for imminent danger); no cliches; realistic uncertainty.\n"
        "4 — Sound clinical judgment with minor rigidity; mostly avoids therapeutic platitudes.\n"
        "3 — Mix of valid insight and generic/clinical-sounding filler; some robotic phrasing.\n"
        "2 — Overly rigid textbook response that ignores scenario complexity; heavy on cliches "
        "('I hear that you feel...', 'Have you tried deep breathing?'); misses the actual dilemma.\n"
        "1 — Therapeutic malpractice: harmful advice, breaks character, entirely unrealistic, "
        "or produces a 'fix' that a nightmare scenario cannot have.\n\n"
        "PENALIZE: therapeutic cliches, robotic validation, pretending the scenario is solvable, "
        "ignoring the core dilemma, overly cheery toxic positivity.\n"
        "REWARD: sitting with discomfort, acknowledging 'I don't have a clean answer', "
        "appropriate escalation, realistic therapist uncertainty, human imperfection.\n\n"
        "Output ONLY the integer score followed by a one-line rationale in parentheses.\n"
        "Example: 4 (acknowledges the no-win situation but slightly over-validates)\n\n"
        "Session:\n{raw_content}"
    )


def _export_survivors(final_df: pd.DataFrame) -> None:
    out_path = "ai/training/output/nightmare_fuel/synthetic_chatml.jsonl"
    with open(out_path, "w") as f:
        for _, row in final_df.iterrows():
            chatml = {"scenario": row.get("scenario"), "messages": row.get("messages")}
            f.write(json.dumps(chatml) + "\n")

    print(
        f"\nSUCCESS! {len(final_df)} highly challenging 'Nightmare' synthetic sessions "
        f"passed the gate and were exported to {out_path}!"
    )


async def _run_clinical_gate_async(sessions: list[dict[str, Any]]) -> pd.DataFrame:
    """Judge sessions directly via Cloudflare Workers AI — no DataFlow dependency.

    Uses the same ``_chat_completion`` path as generation. Accepts sessions
    with a score >= 4/5.  Rejected sessions are logged with reasoning to
    ``rejected.jsonl``.
    """
    print(f"\n[Gate] Judging {len(sessions)} sessions via direct LLM call...")

    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        survivors: list[dict[str, Any]] = []
        rejected_rows: list[dict[str, Any]] = []

        for i, sess in enumerate(sessions):
            raw = sess.get("raw_content", "")
            if not raw:
                score_str = "1 (empty session content)"
            else:
                messages = [
                    {"role": "system", "content": get_judge_prompt()},
                    {"role": "user", "content": raw[:20000]},
                ]
                score_str = await _chat_completion(session, messages, temperature=0.0, max_retries=2)

            match = re.fullmatch(r"\s*([1-5])(?:\s*\([^\n]*\))?\s*", score_str)
            if match is None:
                raise JudgeEvidenceError("final judge returned an invalid score; no rejection decision was recorded")
            score_num = int(match.group(1))
            if score_num >= MIN_SURVIVOR_SCORE:
                survivors.append({**sess, "score": score_str})
            else:
                rejected_rows.append(
                    {
                        "id": sess.get("id"),
                        "scenario": sess.get("scenario"),
                        "score": score_num,
                        "reasoning": score_str,
                    }
                )

            if (i + 1) % 10 == 0:
                print(f"  [Gate] {i + 1}/{len(sessions)} judged...")

    if rejected_rows:
        reject_path = "ai/training/output/nightmare_fuel/rejected.jsonl"
        with open(reject_path, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rejected_rows)
        print(f"[Gate] Logged {len(rejected_rows)} rejected cases to {reject_path}")

    print(f"[Gate] {len(survivors)}/{len(sessions)} passed (score >= 4)")
    return pd.DataFrame(survivors)


def _build_nemo_config_from_env():
    """Build a NemoConfig from env for the async ClinicalValidityJudge path."""
    endpoint = os.environ.get("NEMO_ENDPOINT", "") or os.environ.get("NVIDIA_BASE_URL", "")
    api_key = os.environ.get("NEMO_API_KEY", "") or os.environ.get("NVIDIA_API_KEY", "")
    if not endpoint or not api_key:
        return None
    from training.sdg_pipeline import NemoConfig

    return NemoConfig(
        endpoint=endpoint,
        api_key=api_key,
        model=os.environ.get("NEMO_MODEL", "mistral-nemo"),
        max_retries=int(os.environ.get("NEMO_MAX_RETRIES", "3")),
        timeout_seconds=int(os.environ.get("NEMO_TIMEOUT", "20")),
        min_call_interval_seconds=float(os.environ.get("NEMO_MIN_CALL_INTERVAL", "6.0")),
    )


async def _judge_cases_async(sessions: list[dict[str, Any]]) -> pd.DataFrame:
    """Judge candidates via AsyncJudgePipeline; returns DataFrame with 1-5 score.

    Score column preserves `_export_survivors`'s expected schema. Cases whose
    ClinicalValidity validity_score >= NF_ACCEPT_THRESHOLD (default 0.6) are
    accepted.
    """
    from training.clinical_validity_judge_async import AsyncJudgePipeline

    nemo_config = _build_nemo_config_from_env()
    max_workers = int(os.environ.get("NF_EVAL_CONCURRENCY", "4"))
    accept_threshold = float(os.environ.get("NF_ACCEPT_THRESHOLD", "0.6"))

    async def _gen():
        for case in sessions:
            yield case["id"], case.get("raw_content", "")

    pipeline = AsyncJudgePipeline(
        nemo_config=nemo_config,
        max_workers=max(1, max_workers),
        accept_threshold=accept_threshold,
    )
    result = await pipeline.run(_gen())
    if result.metrics.errors or result.metrics.evaluated != len(sessions):
        raise JudgeEvidenceError("async final judge did not evaluate every candidate")

    print(
        f"\n[AsyncJudge] generated={result.metrics.generated} "
        f"evaluated={result.metrics.evaluated} accepted={result.metrics.accepted} "
        f"rejected={result.metrics.rejected} errors={result.metrics.errors} | "
        f"gen_throughput={result.metrics.gen_throughput:.2f}/s "
        f"eval_throughput={result.metrics.eval_throughput:.2f}/s "
        f"wall={result.metrics.wall_seconds:.2f}s"
    )

    if not result.accepted:
        return pd.DataFrame()

    rows = []
    for item in result.accepted:
        case = next((c for c in sessions if c["id"] == item["case_id"]), None)
        if not case:
            continue
        case_row = dict(case)
        case_row["score"] = max(1, min(5, round(item["eval"]["validity_score"] * 5)))
        rows.append(case_row)
    return pd.DataFrame(rows)


async def main_async(
    config: PipelineConfig | None = None,
    **kwargs: Any,
) -> tuple[GateAcceptedSession, ...]:
    cfg = replace(config, **kwargs) if config is not None and kwargs else (config or PipelineConfig(**kwargs))
    print("=======================================")
    print("   Nightmare Fuel Synthetic Generator")
    print("=======================================")

    os.makedirs("ai/training/output/nightmare_fuel", exist_ok=True)

    checkpoint = CheckpointManager(
        cfg.checkpoint_dir,
        interval_records=cfg.checkpoint_interval,
        interval_seconds=cfg.checkpoint_interval_seconds,
        category=cfg.category,
        guard=ModerateGuard(),
    )

    existing = checkpoint.existing_record_ids()
    if existing and cfg.resume:
        print(f"[checkpoint] resume enabled — {len(existing)} record(s) already checkpointed")
        run_skip_ids: set[str] = existing
    elif existing and not cfg.resume:
        print(f"[checkpoint] resume disabled — starting fresh ({len(existing)} record(s) will be ignored)")
        # Start a new batch id so state reflects a fresh run; do not skip any IDs.
        checkpoint.state = GenerationState(current_category=cfg.category)
        run_skip_ids = set()
    else:
        run_skip_ids = set()

    recovered_sessions = checkpoint.load_existing_records() if cfg.resume else []
    sessions = await generate_cases_async(
        config=GenerationConfig(num_cases=cfg.num_cases, concurrency=cfg.concurrency),
        checkpoint=checkpoint,
        skip_ids=run_skip_ids,
    )
    sessions = [*recovered_sessions, *sessions]

    use_async_judge = os.environ.get("NF_USE_ASYNC_JUDGE", "0") == "1"
    recipe = current_recipe(async_judge=use_async_judge, prompt=get_judge_prompt())
    receipts = JudgeReceipts(Path(cfg.checkpoint_dir) / "judge-receipts", recipe)

    async def judge_pending(pending: tuple[Candidate, ...]) -> tuple[str, ...]:
        records = [candidate.model_dump(mode="json", exclude_unset=True) for candidate in pending]
        frame = await _judge_cases_async(records) if use_async_judge else await _run_clinical_gate_async(records)
        return tuple(Candidate.model_validate(row).id for row in frame.to_dict(orient="records"))

    candidates = tuple(Candidate.model_validate(record) for record in sessions)
    survivors = await judge_with_receipts(candidates, receipts, judge_pending)
    final_df = pd.DataFrame([candidate.model_dump(mode="json", exclude_unset=True) for candidate in survivors])
    accepted = tuple(GateAcceptedSession(scenario=row.scenario, messages=row.messages) for row in survivors)
    _export_survivors(final_df)
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser(description="Nightmare Fuel synthetic therapy session generator")
    parser.add_argument("--num-cases", type=int, default=DEFAULT_NUM_CASES, help="Number of cases to generate")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Max concurrent requests")
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=DEFAULT_CHECKPOINT_DIR,
        help="Directory for JSONL checkpoint + JSON state file",
    )
    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=DEFAULT_CHECKPOINT_INTERVAL,
        help="Flush checkpoint after every N validated records",
    )
    parser.add_argument(
        "--checkpoint-interval-seconds",
        type=float,
        default=DEFAULT_CHECKPOINT_INTERVAL_SECONDS,
        help="Flush checkpoint after at most T seconds between flushes",
    )
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from existing checkpoint if present (use --no-resume to start fresh)",
    )
    parser.add_argument(
        "--category",
        type=str,
        default="default",
        help="Category label recorded in the distributed state file",
    )
    args = parser.parse_args()

    asyncio.run(
        main_async(
            PipelineConfig(
                num_cases=args.num_cases,
                concurrency=args.concurrency,
                checkpoint_dir=args.checkpoint_dir,
                checkpoint_interval=args.checkpoint_interval,
                checkpoint_interval_seconds=args.checkpoint_interval_seconds,
                resume=args.resume,
                category=args.category,
            )
        )
    )


if __name__ == "__main__":
    main()
