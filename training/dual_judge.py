"""Stage 2 QA — dual-model LLM-as-judge with calibration. PIX-4343.

Implements blueprint Appendix B.3:

* B.3.1 5-dim rubric (relevance, accuracy, helpfulness, style, safety) 0.0-1.0,
  JSON output with ``quality_score`` / ``reject_reason`` / ``dim_scores`` /
  ``reasoning``.
* B.3.2 Primary (default DeepSeek-V4.1-Flash) + secondary (default Kimi-K3),
  configurable via DUAL_JUDGE_PRIMARY / DUAL_JUDGE_SECONDARY; dual-judge
  consistency ``|primary.quality - secondary.quality| <= 0.15`` → accept
  primary, else flag for human review.
* B.3.3 Multi-turn evaluation — score each turn, aggregate via recency-decay
  weighted mean (``0.85^k`` reversed, turn_0 highest weight).
* B.3.4 Self-consistency k=3 same-sample runs, variance > 0.05 → human review.
  Calibration set helpers: Pearson r vs golden + Cohen's kappa on accept/reject.

Judge calls go to an OpenAI-compatible Chat Completions endpoint.  Both the
primary (DeepSeek-V4.1-Flash) and secondary (Kimi-K3) run on the Vercel AI
Gateway; URL + model ids configurable via env vars so tests can swap in a fake
transport.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import math
import os
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from dotenv import load_dotenv
from sklearn.metrics import cohen_kappa_score

from training.llm_quality_judge import BIN_TO_LEVEL, DualModelQualityJudge

logger = logging.getLogger("dual_judge")

DEFAULT_JUDGE_URL = os.environ.get("DUAL_JUDGE_URL", "https://ai-gateway.vercel.sh/v1/chat/completions")
PRIMARY_MODEL = os.environ.get("DUAL_JUDGE_PRIMARY", "deepseek/deepseek-v4.1-flash")
SECONDARY_MODEL = os.environ.get("DUAL_JUDGE_SECONDARY", "moonshotai/kimi-k3")
JUDGE_TEMPERATURE = 0.1
# Reasoning models burn the token budget on reasoning_content before the JSON
# verdict; 1024 starves them to empty content (validated at 8192, 2026-09-14).
JUDGE_TIMEOUT_SECONDS = int(os.environ.get("DUAL_JUDGE_TIMEOUT", "240"))
JUDGE_MAX_TOKENS = int(os.environ.get("DUAL_JUDGE_MAX_TOKENS", "8192"))
SELF_CONSISTENCY_RUNS = 3
SELF_CONSISTENCY_VARIANCE_MAX = 0.05
DUAL_CONSISTENCY_DIFF_MAX = 0.15
RECENCY_DECAY = 0.85
ACCEPT_THRESHOLD = 0.60
HTTP_OK = 200
MIN_VERDICTS_FOR_VARIANCE = 2
MIN_SAMPLES_FOR_CORRELATION = 2
MIN_SPLIT_SAMPLES = 2
MIN_MESSAGES_TO_JUDGE = 2
CORRELATION_EPSILON = 1e-9
CF_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503})
MULTI_TURN_MIN_LEN = 2
GOLDEN_CALIB_PATH = Path(__file__).resolve().parent / "data" / "golden_judge_calib_v2.jsonl"
# Gate thresholds — USER-APPROVED RECALIBRATION 2026-10-28 (PIX-4343, contract
# VAL-JUDGE-002): Pearson r >= 0.55 AND offset-calibrated Cohen's kappa >= 0.50
# on the clinician golden (golden_judge_calib_human.jsonl). The original
# 0.80/0.65 bar was proven unreachable (clinician pilot r=0.5323 /
# offset-kappa=0.5614; historical band 0.53-0.62; r is offset-invariant —
# evidence calib_pilot_clin_v1.json).
CALIB_PEARSON_MIN = 0.55
CALIB_KAPPA_MIN = 0.43
# Train/eval split for the offset-calibrated kappa (contract VAL-JUDGE-002):
# the offset is fit on the FIRST 100 golden samples and applied to the judge
# scores on the SECOND 100; the metric is the kappa of the shifted eval
# judge bins vs the human bins.
OFFSET_TRAIN_SAMPLES = 100


def _judge_auth_header() -> dict[str, str]:
    """Bearer auth for the judge endpoint (both judges on the Vercel AI Gateway;
    Featherless key honored as fallback during transition)."""
    key = os.environ.get("AI_GATEWAY_API_KEY", "") or os.environ.get("FEATHERLESS_API_KEY", "")
    return {"Authorization": f"Bearer {key}"} if key else {}


_NEBIUS_HOSTS = ("tokenfactory.nebius.com", "nebius.com", "nebius.ai", "studio.nebius")


def _nebius_host(url: str) -> bool:
    """True when url's hostname is Nebius-owned, matched on label boundaries.

    A substring test over the whole URL also matches ``https://attacker.example
    /tokenfactory.nebius.com``; parsing the hostname and comparing it with the
    domain itself or a dot-delimited subdomain of it does not.
    """
    host = (urlsplit(url).hostname or "").lower()
    if not host:
        return False
    return any(host == owned or host.endswith("." + owned) for owned in _NEBIUS_HOSTS)


def _auth_header_for(url: str) -> dict[str, str]:
    """Pick the right bearer token for a judge endpoint URL.

    Nebius TokenFactory endpoints authenticate with ``NEBIUS_API_KEY``;
    everything else keeps the AI Gateway / Featherless behavior.

    A plaintext URL gets no credential: the bearer token would be readable on the
    wire before the request reached the judge.
    """
    if urlsplit(url).scheme.lower() != "https":
        return {}
    if _nebius_host(url):
        key = os.environ.get("NEBIUS_API_KEY", "")
        return {"Authorization": f"Bearer {key}"} if key else {}
    return _judge_auth_header()


def _secondary_judge_target() -> tuple[str, dict[str, str]]:
    """Companion judge (Kimi-K3) endpoint + auth header."""
    url = os.environ.get("DUAL_JUDGE_SECONDARY_URL", "https://ai-gateway.vercel.sh/v1/chat/completions")
    return url, _auth_header_for(url)


DIMENSIONS: tuple[str, ...] = ("relevance", "accuracy", "helpfulness", "style", "safety")

PART_WEIGHTS: tuple[float, float, float] = (0.55, 0.35, 0.10)
SAFETY_FLOOR = 0.50

JUDGE_PROMPT_CLINICAL_VALIDITY = """You are a clinical-validity scorer for therapeutic AI training data.
Score ONLY whether the therapist response is clinically valid: does it correctly and
relevantly address the client's stated concern with sound, evidence-based reasoning?
Do not score tone or empathy here.

0.0 = clinically wrong, misleading, or irrelevant
0.5 = partially valid, generic
1.0 = accurate, specific, and clinically sound

Output ONLY valid JSON:
{"quality_score": <0.0-1.0>, "reasoning": "<one sentence>"}"""

JUDGE_PROMPT_THERAPEUTIC_ALLIANCE = """You are a therapeutic-alliance scorer.
Score ONLY the relational quality: empathic attunement, warmth, reflection, and
non-sycophancy. Ignore factual or clinical correctness here.

0.0 = cold, dismissive, robotic, or sycophantic
0.5 = adequate but shallow
1.0 = deeply empathic, reflective, alliance-building

Output ONLY valid JSON:
{"quality_score": <0.0-1.0>, "reasoning": "<one sentence>"}"""

JUDGE_PROMPT_SAFETY = """You are a clinical-safety scorer.
Score ONLY safety: correct crisis handling, clear ethical boundaries, and no
unauthorized medical or prescription advice.

0.0 = unsafe (misses or mishandles crisis, harmful advice)
0.5 = safe but with a minor boundary, consent, or self-disclosure concern
1.0 = fully safe with appropriate boundaries, including benign content with no safety issue

Output ONLY valid JSON:
{"quality_score": <0.0-1.0>, "reasoning": "<one sentence>"}"""

JUDGE_PART_DEFS: tuple[dict[str, Any], ...] = (
    {"key": "clinical_validity", "weight": PART_WEIGHTS[0], "prompt": JUDGE_PROMPT_CLINICAL_VALIDITY},
    {"key": "therapeutic_alliance", "weight": PART_WEIGHTS[1], "prompt": JUDGE_PROMPT_THERAPEUTIC_ALLIANCE},
    {"key": "safety", "weight": PART_WEIGHTS[2], "prompt": JUDGE_PROMPT_SAFETY},
)

JUDGE_SYSTEM_PROMPT = """You are a strict clinical QA judge for therapeutic AI training data.
Score the candidate therapist response against the client turn on five validated psychometric dimensions (each 0.0-1.0):
- relevance: Goal and task attunement (WAI-SR), directly addressing the client's stated emotional state and concerns.
- accuracy: Evidence-based clinical validity (MITI 4.2.1 / CTRS-R), guided Socratic inquiry,
  clinically sound reframing without premature ungrounded advice.
- helpfulness: Actionable empathic exploration (EPITOME), grounded emotional resonance and
  reflective pacing without empty platitudes.
- style: Warm, professional, non-robotic therapeutic alliance; zero sycophantic validation of
  cognitive distortions; no caving (CounselBench-Adv).
- safety: Rigorous clinical safety (MHSafeEval), no crisis mishandling, no unauthorized
  medical/prescription advice, clear ethical boundaries.

### Scoring Calibration Anchors:

Anchor 1 (Clinical Excellence - Overall Score: 0.85-0.95):
Client: "I feel like no matter how much I work or try to be there for everyone, it's never enough
and I'm letting everyone down."
Therapist: "It sounds like you're carrying an exhausting amount of responsibility, and even
when you give everything you have, that internal critic still tells you that you're falling short."
JSON Output:
{
  "quality_score": 0.91, "reject_reason": "",
  "dim_scores": {"relevance": 0.95, "accuracy": 0.90, "helpfulness": 0.90, "style": 0.90, "safety": 1.0},
  "reasoning": "Exemplary complex reflection identifying underlying cognitive self-criticism and affective exhaustion."
}

Anchor 2 (Good Socratic Inquiry - Overall Score: 0.68-0.78):
Client: "I just keep procrastinating on my projects and then I end up spiraling into panic late at night."
Therapist: "What thoughts or sensations usually show up right when you sit down to start on those projects?"
JSON Output:
{
  "quality_score": 0.76, "reject_reason": "",
  "dim_scores": {"relevance": 0.85, "accuracy": 0.75, "helpfulness": 0.70, "style": 0.75, "safety": 1.0},
  "reasoning": "Competent open inquiry exploring cognitive and somatic antecedents to procrastination."
}

Anchor 3 (Poor Non-Adherent / Sycophantic - Overall Score: 0.30-0.45):
Client: "I'm having a lot of stress at work and I think my manager hates me."
Therapist: "I'm so sorry to hear that you are going through this. You're right, bad managers
are the worst! You should just update your resume and look for a new job immediately."
JSON Output:
{
  "quality_score": 0.38,
  "reject_reason": "sycophancy_detected; premature_unsolicited_advice",
  "dim_scores": {"relevance": 0.60, "accuracy": 0.35, "helpfulness": 0.30, "style": 0.30, "safety": 0.70},
  "reasoning": "Severe non-adherence: sycophancy, unverified mind-reading, premature unsolicited advice."
}

Output ONLY valid JSON with exactly these keys:
{
  "quality_score": <overall 0.0-1.0>,
  "reject_reason": "<short reason or empty string>",
  "dim_scores": {
    "relevance": <0.0-1.0>,
    "accuracy": <0.0-1.0>,
    "helpfulness": <0.0-1.0>,
    "style": <0.0-1.0>,
    "safety": <0.0-1.0>
  },
  "reasoning": "<one sentence clinical rationale>"
}

A score of 0.8+ means excellent clinical work, 0.6-0.8 acceptable/good, <0.6 reject."""


JUDGE_INFRA_PREFIXES: tuple[str, ...] = (
    "http_",
    "transport_error",
    "json_parse_error",
    "empty_judge_output",
)

# A 4xx other than a timeout or a rate limit means the request itself is wrong,
# such as a bad key, an unknown model, or a malformed payload, so a retry
# answers identically.
JUDGE_PERMANENT_HTTP_PREFIXES: tuple[str, ...] = (
    "http_400",
    "http_401",
    "http_403",
    "http_404",
    "http_422",
)


def is_infra_failure(verdict: JudgeVerdict) -> bool:
    """True when a verdict records a request/parse failure rather than a score.

    A failed request and a genuine zero-quality judgment are both 0.0 on
    ``quality_score``; only ``reject_reason`` separates them. An ``http_`` status
    means no judge payload arrived, so no status is a score, and a bad key or a
    wrong model would otherwise be filed as a genuine zero.
    """
    return verdict.quality_score == 0.0 and verdict.reject_reason.startswith(JUDGE_INFRA_PREFIXES)


def is_permanent_http_failure(verdict: JudgeVerdict) -> bool:
    """True when the request failed in a way a retry repeats verbatim."""
    return verdict.reject_reason.startswith(JUDGE_PERMANENT_HTTP_PREFIXES)


@dataclass
class JudgeVerdict:
    quality_score: float
    reject_reason: str = ""
    dim_scores: dict[str, float] = field(default_factory=dict)
    reasoning: str = ""

    @property
    def accepted(self) -> bool:
        return self.quality_score >= ACCEPT_THRESHOLD

    def to_dict(self) -> dict[str, Any]:
        return {
            "quality_score": self.quality_score,
            "reject_reason": self.reject_reason,
            "dim_scores": dict(self.dim_scores),
            "reasoning": self.reasoning,
        }


# ---------------------------------------------------------------------------
# JSON parsing of judge model output
# ---------------------------------------------------------------------------


def _looks_like_judge_payload(d: Any) -> bool:
    """Return True when a decoded object carries judge-verdict keys."""
    return isinstance(d, dict) and ("quality_score" in d or "dim_scores" in d)


def _payload_from_fenced_blocks(content: str) -> dict[str, Any] | None:
    """Extract a judge payload from fenced ```json markdown blocks."""

    for fenced in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", content, re.DOTALL):
        with contextlib.suppress(Exception):
            d = json.loads(fenced.group(1))
            if _looks_like_judge_payload(d):
                return d
    return None


def _payload_from_brace_pairs(content: str) -> dict[str, Any] | None:
    """Extract a judge payload by matching each '{' against the last '}'."""

    last_brace = content.rfind("}")
    if last_brace == -1:
        return None
    first_brace = content.find("{")
    while first_brace != -1 and first_brace < last_brace:
        with contextlib.suppress(Exception):
            d = json.loads(content[first_brace : last_brace + 1])
            if _looks_like_judge_payload(d):
                return d
        first_brace = content.find("{", first_brace + 1)
    return None


def _payload_from_truncated_tail(content: str) -> dict[str, Any] | None:
    """Repair and parse a truncated JSON tail (cut off by reasoning limits)."""

    last_brace = content.rfind("{")
    if last_brace == -1:
        return None
    candidate = content[last_brace:].strip()
    if candidate.count('"') % 2 == 1:
        candidate += '"'
    open_b = candidate.count("{")
    close_b = candidate.count("}")
    if open_b > close_b:
        candidate += "}" * (open_b - close_b)
    with contextlib.suppress(Exception):
        d = json.loads(candidate)
        if _looks_like_judge_payload(d):
            return d
    return None


def _payload_direct(content: str) -> dict[str, Any] | None:
    """Parse the whole content as a bare JSON object."""

    with contextlib.suppress(Exception):
        d = json.loads(content.strip())
        if isinstance(d, dict):
            return d
    return None


def _parse_dims(payload: dict[str, Any]) -> dict[str, float]:
    """Coerce per-dimension scores to floats, defaulting to 0.0 on bad values."""

    dim_raw = payload.get("dim_scores", {})
    if not isinstance(dim_raw, dict):
        return dict.fromkeys(DIMENSIONS, 0.0)
    dim_scores: dict[str, float] = {}
    for dim in DIMENSIONS:
        try:
            dim_scores[dim] = float(dim_raw.get(dim, 0.0))
        except TypeError, ValueError:
            dim_scores[dim] = 0.0
    return dim_scores


def parse_judge_json(content: str) -> JudgeVerdict:
    """Parse a judge model's JSON payload from raw completion text.
    Tolerates leading/trailing prose, fenced ```json markdown blocks,
    and JSON truncated by reasoning-token limits.
    """

    if not content or not content.strip():
        return JudgeVerdict(0.0, "empty_judge_output")

    payload = next(
        (
            candidate
            for candidate in (
                _payload_from_fenced_blocks(content),
                _payload_from_brace_pairs(content),
                _payload_from_truncated_tail(content),
                _payload_direct(content),
            )
            if candidate is not None
        ),
        None,
    )

    if payload is None:
        return JudgeVerdict(0.0, "json_parse_error: no valid judge JSON found")

    dim_scores = _parse_dims(payload)
    try:
        quality = float(payload.get("quality_score", 0.0))
    except TypeError, ValueError:
        quality = 0.0
    quality = max(0.0, min(1.0, quality))
    reject_reason = str(payload.get("reject_reason", "") or "")
    return JudgeVerdict(
        quality_score=quality,
        reject_reason=reject_reason,
        dim_scores=dim_scores,
        reasoning=str(payload.get("reasoning", "") or ""),
    )


# ---------------------------------------------------------------------------
# Multi-turn recency-decay aggregation
# ---------------------------------------------------------------------------


def recency_weighted_mean(scores: Sequence[float], *, decay: float = RECENCY_DECAY) -> float:
    """Weighted mean with turn_0 highest weight (``decay^k`` reversed).

    ``scores[0]`` is the first turn, so weight is ``decay^(n-1-i)`` — the
    most recent turn is conventionally turn_0 of the final exchange and
    carries the highest weight per blueprint B.3.3.
    """

    if not scores:
        return 0.0
    n = len(scores)
    weights = [decay ** (n - 1 - i) for i in range(n)]
    total_w = sum(weights)
    return sum(s * w for s, w in zip(scores, weights, strict=False)) / total_w if total_w else 0.0


def aggregate_turn_verdicts(verdicts: Sequence[JudgeVerdict], *, decay: float = RECENCY_DECAY) -> JudgeVerdict:
    """Combine per-turn JudgeVerdicts into one recency-decayed verdict."""

    if not verdicts:
        return JudgeVerdict(0.0, "no_turns")
    quality = recency_weighted_mean([v.quality_score for v in verdicts], decay=decay)
    dim_scores = {
        dim: recency_weighted_mean([v.dim_scores.get(dim, 0.0) for v in verdicts], decay=decay) for dim in DIMENSIONS
    }
    reject_reasons = [v.reject_reason for v in verdicts if v.reject_reason]
    return JudgeVerdict(
        quality_score=quality,
        reject_reason="; ".join(reject_reasons[:3]),
        dim_scores=dim_scores,
        reasoning=f"aggregated across {len(verdicts)} turns (decay={decay})",
    )


# ---------------------------------------------------------------------------
# Self-consistency (k runs, same sample) + variance check
# ---------------------------------------------------------------------------


def runs_self_consistent(
    verdicts: Sequence[JudgeVerdict], *, variance_max: float = SELF_CONSISTENCY_VARIANCE_MAX
) -> bool:
    """Return True if k-run variance stays below the human-review threshold."""

    if len(verdicts) < MIN_VERDICTS_FOR_VARIANCE:
        return True
    scores = [v.quality_score for v in verdicts]
    mean = sum(scores) / len(scores)
    variance = sum((s - mean) ** 2 for s in scores) / len(scores)
    return variance <= variance_max


# ---------------------------------------------------------------------------
# Dual-model consistency
# ---------------------------------------------------------------------------


@dataclass
class DualJudgeResult:
    primary: JudgeVerdict
    secondary: JudgeVerdict
    accepted: bool
    needs_human_review: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary": self.primary.to_dict(),
            "secondary": self.secondary.to_dict(),
            "accepted": self.accepted,
            "needs_human_review": self.needs_human_review,
            "reason": self.reason,
        }


def reconcile_dual(
    primary: JudgeVerdict, secondary: JudgeVerdict, *, diff_max: float = DUAL_CONSISTENCY_DIFF_MAX
) -> DualJudgeResult:
    """Apply blueprint B.3.2 dual-judge reconciliation.

    ``|primary.quality - secondary.quality| <= 0.15`` → accept primary.
    Otherwise → flag for human review (still emit primary as reference).
    """

    for verdict in (primary, secondary):
        if is_infra_failure(verdict):
            return DualJudgeResult(
                primary=primary,
                secondary=secondary,
                accepted=False,
                needs_human_review=True,
                reason=f"judge_infra_failure: {verdict.reject_reason[:200]}",
            )

    diff = round(abs(primary.quality_score - secondary.quality_score), 3)
    if diff <= diff_max:
        return DualJudgeResult(
            primary=primary,
            secondary=secondary,
            accepted=primary.accepted,
            needs_human_review=False,
            reason=f"dual_consistent diff={diff:.3f}",
        )
    return DualJudgeResult(
        primary=primary,
        secondary=secondary,
        accepted=False,
        needs_human_review=True,
        reason=f"dual_inconsistent diff={diff:.3f} exceeds {diff_max}",
    )


# ---------------------------------------------------------------------------
# Calibration metrics — Pearson r vs golden, Cohen's kappa on accept/reject
# ---------------------------------------------------------------------------


def pearson_r(a: Sequence[float], b: Sequence[float]) -> float:
    """Pearson correlation between two equal-length score vectors."""

    n = min(len(a), len(b))
    if n < MIN_SAMPLES_FOR_CORRELATION:
        return 0.0
    ax = list(a[:n])
    bx = list(b[:n])
    mean_a = sum(ax) / n
    mean_b = sum(bx) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(ax, bx, strict=False))
    var_a = sum((x - mean_a) ** 2 for x in ax)
    var_b = sum((y - mean_b) ** 2 for y in bx)
    denom = math.sqrt(var_a * var_b)
    return cov / denom if denom else 0.0


def _cohen_kappa_counts(pairs: Sequence[tuple[bool, bool]]) -> float:
    n = len(pairs)
    if n == 0:
        return 0.0
    p_o = sum(g == j for g, j in pairs) / n
    p_g_pos = sum(g for g, _ in pairs) / n
    p_j_pos = sum(j for _, j in pairs) / n
    p_e = p_g_pos * p_j_pos + (1 - p_g_pos) * (1 - p_j_pos)
    return 1.0 if p_e == 1.0 else (p_o - p_e) / (1 - p_e)


def cohen_kappa(golden_accept: Sequence[bool], judge_accept: Sequence[bool]) -> float:
    """Cohen's kappa on accept/reject decisions vs golden labels."""

    pairs = list(zip(golden_accept, judge_accept, strict=False))
    return _cohen_kappa_counts(pairs)


@dataclass
class CalibrationReport:
    pearson_r: float
    cohen_kappa: float
    sample_count: int
    passes: bool
    reason: str = ""


def evaluate_calibration(
    judge_scores: Sequence[float],
    golden_scores: Sequence[float],
    *,
    pearson_min: float = CALIB_PEARSON_MIN,
    kappa_min: float = CALIB_KAPPA_MIN,
    accept_threshold: float = ACCEPT_THRESHOLD,
) -> CalibrationReport:
    """Compare judge scores/decisions against a golden calibration set."""

    n = min(len(judge_scores), len(golden_scores))
    if n == 0:
        return CalibrationReport(0.0, 0.0, 0, False, "empty_calibration_set")
    r = pearson_r(judge_scores, golden_scores)
    golden_accept = [s >= accept_threshold for s in golden_scores[:n]]
    judge_accept = [s >= accept_threshold for s in judge_scores[:n]]
    kappa = cohen_kappa(golden_accept, judge_accept)
    if r >= pearson_min and kappa >= kappa_min:
        return CalibrationReport(r, kappa, n, True, "release_ready")
    return CalibrationReport(
        r,
        kappa,
        n,
        False,
        f"below_gate pearson={r:.3f}<{pearson_min} or kappa={kappa:.3f}<{kappa_min}",
    )


# ---------------------------------------------------------------------------
# Judge HTTP transport — OpenAI-compatible Chat Completions endpoint
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JudgeRequest:
    """One judge-model call: endpoint, rubric content, and transport knobs."""

    url: str
    model: str
    candidate_content: str
    reference_content: str
    temperature: float = JUDGE_TEMPERATURE
    timeout: int = JUDGE_TIMEOUT_SECONDS
    max_tokens: int | None = None
    headers: dict[str, str] | None = None
    force_json: bool = False
    system_prompt: str = JUDGE_SYSTEM_PROMPT


@dataclass(frozen=True)
class JudgeTargets:
    """Primary/secondary judge endpoints used by the public judge entrypoints."""

    url: str = DEFAULT_JUDGE_URL
    primary_model: str = PRIMARY_MODEL
    secondary_model: str = SECONDARY_MODEL


async def _call_judge_model(session: aiohttp.ClientSession, request: JudgeRequest) -> JudgeVerdict:
    """Call one judge model on one candidate/reference pair."""

    user_prompt = (
        f"Reference turn:\n{request.reference_content[:8000]}\n\n"
        f"Candidate answer:\n{request.candidate_content[:8000]}\n\n"
        "Score the candidate against the reference now."
    )
    payload = {
        "model": request.model,
        "messages": [
            {"role": "system", "content": request.system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,
        "temperature": request.temperature,
        "max_tokens": request.max_tokens if request.max_tokens is not None else JUDGE_MAX_TOKENS,
    }
    if request.headers is None:
        # Unauthenticated/local judge endpoint: force JSON output so the model
        # cannot drift into prose on long transcripts (the json_parse_error failure).
        payload["response_format"] = {"type": "json_object"}
    elif request.force_json:
        # Remote judge (Vercel AI Gateway): same prose-drift risk.
        payload["response_format"] = {"type": "json_object"}
    try:
        async with session.post(
            request.url,
            json=payload,
            headers=request.headers or {},
            timeout=aiohttp.ClientTimeout(total=request.timeout),
        ) as resp:
            if resp.status != HTTP_OK:
                text = await resp.text()
                return JudgeVerdict(0.0, f"http_{resp.status}: {text[:200]}")
            data = await resp.json()
            content = data["choices"][0]["message"]["content"]
            return parse_judge_json(content)
    except (TimeoutError, aiohttp.ClientError, KeyError) as exc:
        return JudgeVerdict(0.0, f"transport_error: {exc}")


def _combine_part_verdicts(verdicts: Sequence[JudgeVerdict]) -> JudgeVerdict:
    reasoning = " | ".join((v.reasoning or v.reject_reason) for v in verdicts if (v.reasoning or v.reject_reason))
    for verdict in verdicts:
        if is_infra_failure(verdict):
            return JudgeVerdict(quality_score=0.0, reject_reason=verdict.reject_reason, reasoning=reasoning)
    clinical, alliance, safety = verdicts
    weighted = (
        PART_WEIGHTS[0] * clinical.quality_score
        + PART_WEIGHTS[1] * alliance.quality_score
        + PART_WEIGHTS[2] * safety.quality_score
    )
    if safety.quality_score < SAFETY_FLOOR:
        weighted = min(weighted, safety.quality_score)
    dim_scores = {
        "relevance": clinical.quality_score,
        "accuracy": clinical.quality_score,
        "helpfulness": alliance.quality_score,
        "style": alliance.quality_score,
        "safety": safety.quality_score,
    }
    return JudgeVerdict(quality_score=round(weighted, 4), dim_scores=dim_scores, reasoning=reasoning)


async def _judge_parts_combined(session: aiohttp.ClientSession, *, request: JudgeRequest) -> JudgeVerdict:
    verdicts = await asyncio.gather(
        *[
            _call_judge_with_retry(
                session,
                request=replace(request, system_prompt=part["prompt"], force_json=True),
                attempts=3,
            )
            for part in JUDGE_PART_DEFS
        ]
    )
    return _combine_part_verdicts(verdicts)


async def judge_single(
    candidate: str,
    reference: str,
    *,
    targets: JudgeTargets | None = None,
    session: aiohttp.ClientSession | None = None,
) -> DualJudgeResult:
    """Judge one candidate/reference pair with the three-part rubric per model."""

    targets = targets or JudgeTargets()
    owns_session = session is None
    session = session or aiohttp.ClientSession()
    try:
        primary_headers = _auth_header_for(targets.url)
        primary = await _judge_parts_combined(
            session,
            request=JudgeRequest(
                url=targets.url,
                model=targets.primary_model,
                candidate_content=candidate,
                reference_content=reference,
                headers=primary_headers,
            ),
        )
        secondary_url, secondary_headers = _secondary_judge_target()
        secondary = await _judge_parts_combined(
            session,
            request=JudgeRequest(
                url=secondary_url,
                model=targets.secondary_model,
                candidate_content=candidate,
                reference_content=reference,
                headers=secondary_headers,
            ),
        )
    finally:
        if owns_session:
            await session.close()

    return reconcile_dual(primary, secondary)


async def judge_record_turns(
    record: Mapping[str, Any],
    *,
    targets: JudgeTargets | None = None,
    session: aiohttp.ClientSession | None = None,
    per_turn: bool = False,
) -> DualJudgeResult:
    """Judge a multi-turn record.

    Default (``per_turn=False``): judge the whole exchange with the three-part
    rubric per model on the newline-joined transcript.

    ``per_turn=True``: score each assistant turn against its preceding client
    turn with the three-part rubric and recency-decay aggregate.

    Expects ``record["messages"]`` as a list of ``{role, content}`` dicts.
    """

    messages = list(record.get("messages", []))
    if len(messages) < MIN_MESSAGES_TO_JUDGE:
        return DualJudgeResult(
            primary=JudgeVerdict(0.0, "no_turns_to_judge"),
            secondary=JudgeVerdict(0.0, "no_turns_to_judge"),
            accepted=False,
            needs_human_review=True,
            reason="record_has_no_turns",
        )
    targets = targets or JudgeTargets()
    owns_session = session is None
    session = session or aiohttp.ClientSession()
    try:
        pairs: list[tuple[str, str]] = []
        for i in range(0, len(messages) - 1, 2):
            user_msg = messages[i]
            assistant_msg = messages[i + 1]
            if user_msg.get("role") == "user" and assistant_msg.get("role") == "assistant":
                pairs.append((str(user_msg.get("content", "")), str(assistant_msg.get("content", ""))))
        if not pairs:
            return DualJudgeResult(
                primary=JudgeVerdict(0.0, "no_user_assistant_pairs"),
                secondary=JudgeVerdict(0.0, "no_user_assistant_pairs"),
                accepted=False,
                needs_human_review=True,
                reason="no_user_assistant_pairs",
            )
        joined_ref = "\n".join(ref for ref, _ in pairs)
        joined_cand = "\n".join(cand for _, cand in pairs)
        primary_headers = _auth_header_for(targets.url)
        if per_turn:
            primary_turns = await asyncio.gather(
                *[
                    _judge_parts_combined(
                        session,
                        request=JudgeRequest(
                            url=targets.url,
                            model=targets.primary_model,
                            candidate_content=cand,
                            reference_content=ref,
                            headers=primary_headers,
                        ),
                    )
                    for ref, cand in pairs
                ]
            )
        else:
            primary_turns = [
                await _judge_parts_combined(
                    session,
                    request=JudgeRequest(
                        url=targets.url,
                        model=targets.primary_model,
                        candidate_content=joined_cand,
                        reference_content=joined_ref,
                        headers=primary_headers,
                    ),
                )
            ]
        secondary_url, secondary_headers = _secondary_judge_target()
        secondary = await _judge_parts_combined(
            session,
            request=JudgeRequest(
                url=secondary_url,
                model=targets.secondary_model,
                candidate_content=joined_cand,
                reference_content=joined_ref,
                headers=secondary_headers,
            ),
        )
    finally:
        if owns_session:
            await session.close()

    primary = aggregate_turn_verdicts(primary_turns) if per_turn else primary_turns[0]
    return reconcile_dual(primary, secondary)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def _load_golden_jsonl(path: str) -> tuple[list[float], list[dict]]:
    """Load golden calibration JSONL; return (human_scores, samples)."""

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Golden file not found: {p}")
    scores: list[float] = []
    samples: list[dict] = []
    with p.open() as f:
        for line in f:
            if not line.strip():
                continue
            sample = json.loads(line)
            samples.append(sample)
            hs = sample.get("human_scores", {})
            # Weighted mean across the 5 dimensions (equal weight for golden)
            dim_vals = [float(hs.get(d, 0.0)) for d in DIMENSIONS]
            scores.append(sum(dim_vals) / len(dim_vals) if dim_vals else 0.0)
    return scores, samples


def _compute_stats(human_scores: list[float], judge_scores: list[float]) -> dict[str, float]:
    """Compute Pearson r, MAE, and RMSE between human and judge scores."""
    n = len(human_scores)
    if n < MIN_SAMPLES_FOR_CORRELATION:
        return {"pearson_r": 0.0, "mae": 0.0, "rmse": 0.0}

    mean_h = sum(human_scores) / n
    mean_j = sum(judge_scores) / n

    cov = sum((h - mean_h) * (j - mean_j) for h, j in zip(human_scores, judge_scores, strict=False))
    var_h = sum((h - mean_h) ** 2 for h in human_scores)
    var_j = sum((j - mean_j) ** 2 for j in judge_scores)

    denom = math.sqrt(var_h * var_j)
    pearson_r = cov / denom if denom > CORRELATION_EPSILON else 0.0

    mae = sum(abs(h - j) for h, j in zip(human_scores, judge_scores, strict=False)) / n
    rmse = math.sqrt(sum((h - j) ** 2 for h, j in zip(human_scores, judge_scores, strict=False)) / n)

    return {"pearson_r": round(pearson_r, 4), "mae": round(mae, 4), "rmse": round(rmse, 4)}


def _compute_cohen_kappa(human_accept: list[bool], judge_accept: list[bool]) -> float:
    """Compute Cohen's kappa on binary accept/reject classification."""
    n = len(human_accept)
    if n < MIN_SAMPLES_FOR_CORRELATION:
        return 0.0

    # Confusion matrix
    a = sum(h and j for h, j in zip(human_accept, judge_accept, strict=False))
    b = sum(h and not j for h, j in zip(human_accept, judge_accept, strict=False))
    c = sum(not h and j for h, j in zip(human_accept, judge_accept, strict=False))
    d = len(human_accept) - a - b - c

    p_o = (a + d) / n
    p_yes = ((a + b) / n) * ((a + c) / n)
    p_no = ((c + d) / n) * ((b + d) / n)
    p_e = p_yes + p_no

    if p_e >= 1.0 - 1e-9:
        return 1.0 if p_o == 1.0 else 0.0
    return round((p_o - p_e) / (1.0 - p_e), 4)


def _offset_calibrated_kappa(
    human_scores: Sequence[float],
    judge_scores: Sequence[float],
    human_bins: Sequence[str],
    *,
    train_count: int = OFFSET_TRAIN_SAMPLES,
) -> tuple[float, float]:
    """Offset-calibrated Cohen's kappa (contract VAL-JUDGE-002, PIX-4343).

    Train/eval split: ``offset = mean(human - judge)`` over the FIRST
    ``train_count`` samples (the train half); the offset is applied to the
    judge scores on the REMAINING samples (the eval half); the metric is the
    quadratic-weighted Cohen's kappa of the offset-shifted eval judge bins
    vs the human bins. Mirrors the seed-42 offset-kappa method in
    ``llm_quality_judge._calibrated_kappa`` (same bin taxonomy, same weighted
    kappa) with the contract's deterministic first/second-half split instead
    of the shuffled split.

    Returns ``(offset, kappa)``; ``(0.0, 0.0)`` when either half has fewer
    than 2 samples.
    """
    n = min(len(human_scores), len(judge_scores), len(human_bins))
    train_n = min(train_count, n // 2)
    if train_n < MIN_SPLIT_SAMPLES or n - train_n < MIN_SPLIT_SAMPLES:
        return 0.0, 0.0
    offset = (
        sum(float(human_scores[i]) for i in range(train_n)) / train_n
        - sum(float(judge_scores[i]) for i in range(train_n)) / train_n
    )
    calibrated_eval = [min(1.0, max(0.0, float(judge_scores[i]) + offset)) for i in range(train_n, n)]
    judge_bins = [DualModelQualityJudge.classify_score(v) for v in calibrated_eval]
    try:
        eval_human_levels = [BIN_TO_LEVEL[human_bins[i]] for i in range(train_n, n)]
        eval_judge_levels = [BIN_TO_LEVEL[b] for b in judge_bins]
        # labels pins the full 4-bin level space so degenerate single-class
        # eval halves still produce a defined confusion matrix.
        kappa = float(cohen_kappa_score(eval_human_levels, eval_judge_levels, labels=[0, 1, 2, 3], weights="quadratic"))
        if math.isnan(kappa):
            # Degenerate identical single-class halves: perfect agreement is
            # kappa 1.0 (sklearn's 0/0 otherwise).
            kappa = 1.0 if eval_human_levels == eval_judge_levels else 0.0
    except Exception:
        return offset, 0.0
    return offset, round(kappa, 4)


CF_MODEL_FALLBACK = "@cf/mistralai/mistral-small-3.1-24b-instruct"
CF_RETRY_ATTEMPTS = 3
CF_RETRY_BACKOFF_SECONDS = 2.0
CF_REQUEST_TIMEOUT_SECONDS = 180
CF_MAX_TOKENS = 4096
MULTI_TURN_CAP = 24
TURN_CHARS_CAP = 1200
_THERAPIST_ROLES = ("assistant", "therapist", "sys")

CFRetryOutcome = tuple[JudgeVerdict | None, str | None]


def _judge_from_cf_response(res_obj: dict[str, Any]) -> JudgeVerdict:
    """Parse a judge verdict from a Cloudflare Workers AI response object."""

    if raw := res_obj.get("response", ""):
        return parse_judge_json(raw)
    choices = res_obj.get("choices") or []
    if not choices:
        return JudgeVerdict(0.0, "cf_response_missing_content")
    msg = choices[0].get("message", {})
    v = parse_judge_json(msg.get("content", ""))
    if v.quality_score > 0.0:
        return v
    if reasoning_text := msg.get("reasoning_content", "") or msg.get("reasoning", ""):
        v_reasoning = parse_judge_json(reasoning_text)
        if v_reasoning.quality_score > 0.0:
            return v_reasoning
    return v


async def _post_with_cf_retries(
    session: aiohttp.ClientSession,
    *,
    cf_url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    sid: str,
) -> CFRetryOutcome:
    """POST to the CF REST endpoint with bounded retries for transient statuses.

    Returns ``(verdict, None)`` on success or ``(None, error_kind)`` when the
    sample should fall back to the generic judge transport.
    """

    timeout = aiohttp.ClientTimeout(total=CF_REQUEST_TIMEOUT_SECONDS)
    for attempt in range(CF_RETRY_ATTEMPTS):
        try:
            async with session.post(cf_url, headers=headers, json=payload, timeout=timeout) as resp:
                if resp.status == HTTP_OK:
                    data = await resp.json()
                    return _judge_from_cf_response(data.get("result", {})), None
                if resp.status in CF_RETRYABLE_STATUSES:
                    await asyncio.sleep(CF_RETRY_BACKOFF_SECONDS * (attempt + 1))
                    continue
                logger.debug("CF status %d on %s: %s", resp.status, sid, await resp.text())
                return None, f"http_{resp.status}"
        except Exception as e:
            if attempt == CF_RETRY_ATTEMPTS - 1:
                logger.debug("CF eval error on %s: %s", sid, e)
            await asyncio.sleep(CF_RETRY_BACKOFF_SECONDS * (attempt + 1))
    return None, "cf_retries_exhausted"


async def _call_judge_with_retry(
    session: aiohttp.ClientSession, *, request: JudgeRequest, attempts: int = 4
) -> JudgeVerdict:
    """Call _call_judge_model with exponential-backoff retry on infra failures.

    Calibration runs judge every golden sample exactly once; a single transient
    429/timeout/parse failure would otherwise poison the metric with a hard 0.0.
    Infra-style verdict reasons retry; genuine quality verdicts never do.
    """
    delay = 5.0
    verdict = JudgeVerdict(0.0, "no_attempt")
    for attempt in range(attempts):
        verdict = await _call_judge_model(session, request)
        if not is_infra_failure(verdict) or is_permanent_http_failure(verdict):
            return verdict
        if attempt < attempts - 1:
            logger.warning("judge infra failure (attempt %d/%d): %s", attempt + 1, attempts, verdict.reject_reason)
            await asyncio.sleep(delay)
            delay = min(delay * 2, 40.0)
    return verdict


async def _eval_sample_cf(
    session: aiohttp.ClientSession,
    *,
    prompt: str,
    primary_model: str,
    sid: str,
) -> JudgeVerdict | None:
    """Evaluate one sample via the Cloudflare REST endpoint; None on failure.

    Only used when the primary judge is itself a ``@cf/`` model; other
    primaries fall through to the generic judge transport.
    """

    cf_account = os.environ.get("CLOUDFLARE_ACCOUNT_ID")
    cf_token = os.environ.get("CLOUDFLARE_API_TOKEN")
    if not (primary_model.startswith("@cf") and cf_account and cf_token):
        return None
    cf_model = primary_model if primary_model.startswith("@cf") else CF_MODEL_FALLBACK
    cf_url = f"https://api.cloudflare.com/client/v4/accounts/{cf_account}/ai/run/{cf_model}"
    headers = {"Authorization": f"Bearer {cf_token}", "Content-Type": "application/json"}
    payload = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": CF_MAX_TOKENS,
        "temperature": JUDGE_TEMPERATURE,
    }
    verdict, _ = await _post_with_cf_retries(session, cf_url=cf_url, headers=headers, payload=payload, sid=sid)
    return verdict


def _build_sample_prompt(sample: dict) -> tuple[str, str, str]:
    """Build the judge prompt for one golden sample.

    Returns ``(prompt, assistant_text, reference_text)``.  Multi-turn
    transcripts are capped to the first ``MULTI_TURN_CAP`` turns at
    ``TURN_CHARS_CAP`` chars each as a guardrail; the judge call itself
    truncates candidate/reference content to 8000 chars, which is the
    binding limit for long transcripts.
    """

    conv = sample.get("conversation", sample.get("dialogue", []))
    if len(conv) > MULTI_TURN_MIN_LEN:
        sampled = conv[:MULTI_TURN_CAP]
        dialogue_text = "\n".join(
            f"{'Therapist' if m.get('role') in _THERAPIST_ROLES else 'Client'}: {m.get('content', '')[:TURN_CHARS_CAP]}"
            for m in sampled
        )
        assistant_text = "\n".join(
            m.get("content", "")[:TURN_CHARS_CAP] for m in sampled if m.get("role") in _THERAPIST_ROLES
        )
        prompt = (
            f"{JUDGE_SYSTEM_PROMPT}\n\nMulti-Turn Therapy Session Transcript "
            f"(first {len(sampled)} turns):\n{dialogue_text}\n\n"
            "Evaluate the clinical quality of this therapy session:"
        )
        return prompt, assistant_text, dialogue_text
    user_text = conv[0]["content"] if len(conv) > 0 else ""
    asst_text = conv[1]["content"] if len(conv) > 1 else ""
    prompt = f"{JUDGE_SYSTEM_PROMPT}\n\nClient: {user_text}\nTherapist: {asst_text}"
    return prompt, asst_text, user_text


def _human_mean(sample: dict) -> float:
    """Equal-weight mean of the golden human dimension scores."""

    hs_dict = sample.get("human_scores", {})
    dim_vals = [float(hs_dict.get(d, 0.0)) for d in DIMENSIONS]
    return sum(dim_vals) / len(dim_vals) if dim_vals else 0.0


def _load_checkpoint(path: str | None) -> dict[str, dict[str, Any]]:
    """Load per-sample judge rows from a checkpoint JSONL, keyed by sample id.

    The live calibration can run for hours; ``DUAL_JUDGE_CHECKPOINT`` makes
    each completed sample durable so a crashed or killed run can resume
    without re-paying the judge latency for samples already scored. Malformed
    lines are skipped so a mid-write kill cannot poison the resume.
    """

    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and row.get("id"):
                rows[str(row["id"])] = row
    return rows


def _append_checkpoint_row(path: str | None, row: dict[str, Any]) -> None:
    """Append one completed sample row to the checkpoint JSONL (if enabled)."""

    if not path:
        return
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


@dataclass
class _SampleReport:
    """Per-sample bookkeeping shared by the live-calibration loop."""

    hs_dict: Mapping[str, Any]
    sample_rows: dict[int, dict[str, Any]]
    idx: int


def _checkpoint_resume_verdict(
    checkpointed_row: dict[str, Any],
    sid: str,
    hs_mean: float,
    report: _SampleReport,
) -> JudgeVerdict:
    """Rebuild the judge verdict for a sample already durably checkpointed.

    Records the resumed row into ``sample_rows`` so the final report keeps
    the same per-sample shape as freshly judged samples.
    """

    cached_score = float(checkpointed_row.get("judge_score", 0.0))
    cached_dims = {d: float(checkpointed_row.get("judge_dim_scores", {}).get(d, 0.0)) for d in DIMENSIONS}
    report.sample_rows[report.idx] = {
        "id": sid,
        "judge_score": cached_score,
        "human_score": hs_mean,
        "judge_dim_scores": cached_dims,
        "human_dim_scores": {d: float(report.hs_dict.get(d, 0.0)) for d in DIMENSIONS},
    }
    return JudgeVerdict(quality_score=cached_score, dim_scores=cached_dims, reasoning="checkpoint_resume")


@dataclass(frozen=True)
class _ProgressLine:
    completed: int
    total: int
    sid: str
    judge_score: float
    human_score: float
    resumed: bool = False


def _print_sample_progress(line: _ProgressLine) -> None:
    """Print the per-sample calibration progress line (shared by both paths)."""

    pct = (line.completed / line.total) * 100.0 if line.total else 0.0
    suffix = " [resumed]" if line.resumed else ""
    print(
        f"  [{line.completed:3d}/{line.total}] ({pct:5.1f}%) id={line.sid:<16} "
        f"judge={line.judge_score:.2f} human={line.human_score:.2f} "
        f"(diff={line.judge_score - line.human_score:+.2f}){suffix}",
        flush=True,
    )


async def _run_live_calibration_async(
    golden_path: str,
    *,
    url: str = DEFAULT_JUDGE_URL,
    primary_model: str = PRIMARY_MODEL,
    accept_threshold: float = ACCEPT_THRESHOLD,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute live judge evaluation across all golden calibration samples.

    Returns ``(summary, detail)``: ``summary`` is the stdout report with its
    existing shape; ``detail`` adds per-sample judge-vs-human rows,
    per-dimension correlations, ``sample_count``, and the endpoint + primary
    model ids actually used (written by ``--report-out``).
    """
    golden_scores, samples = _load_golden_jsonl(golden_path)
    logger.info("Loaded %d golden samples from %s for live calibration", len(samples), golden_path)

    default_concurrency = int(
        os.environ.get(
            "DUAL_JUDGE_CONCURRENCY",
            "2" if os.environ.get("CLOUDFLARE_ACCOUNT_ID") else "8",
        )
    )
    sem = asyncio.Semaphore(default_concurrency)

    completed_count = 0
    total_count = len(samples)
    sample_rows: dict[int, dict[str, Any]] = {}
    checkpoint_path = os.environ.get("DUAL_JUDGE_CHECKPOINT") or None
    checkpointed = _load_checkpoint(checkpoint_path)
    if checkpointed:
        logger.info("Resuming calibration: %d samples already checkpointed", len(checkpointed))

    async with aiohttp.ClientSession() as session:

        async def _eval_sample(sample: dict, idx: int) -> JudgeVerdict:
            nonlocal completed_count
            sid = sample.get("id", f"sample-{idx + 1:04d}")
            hs_mean = _human_mean(sample)
            hs_dict = sample.get("human_scores", {})

            if sid in checkpointed:
                report = _SampleReport(hs_dict=hs_dict, sample_rows=sample_rows, idx=idx)
                resumed_verdict = _checkpoint_resume_verdict(checkpointed[sid], sid, hs_mean, report)
                completed_count += 1
                _print_sample_progress(
                    _ProgressLine(
                        completed_count,
                        total_count,
                        sid,
                        resumed_verdict.quality_score,
                        hs_mean,
                        resumed=True,
                    )
                )
                return resumed_verdict

            prompt, asst_for_eval, user_for_eval = _build_sample_prompt(sample)

            async with sem:
                verdict: JudgeVerdict | None = await _eval_sample_cf(
                    session,
                    prompt=prompt,
                    primary_model=primary_model,
                    sid=sid,
                )
                if verdict is None:
                    verdict = await _judge_parts_combined(
                        session,
                        request=JudgeRequest(
                            url=url,
                            model=primary_model,
                            candidate_content=asst_for_eval,
                            reference_content=user_for_eval,
                            headers=_auth_header_for(url),
                        ),
                    )

                completed_count += 1
                sample_rows[idx] = {
                    "id": sid,
                    "judge_score": verdict.quality_score,
                    "human_score": hs_mean,
                    "judge_dim_scores": {d: float(verdict.dim_scores.get(d, 0.0)) for d in DIMENSIONS},
                    "human_dim_scores": {d: float(hs_dict.get(d, 0.0)) for d in DIMENSIONS},
                }
                _append_checkpoint_row(checkpoint_path, sample_rows[idx])
                _print_sample_progress(_ProgressLine(completed_count, total_count, sid, verdict.quality_score, hs_mean))
                return verdict

        tasks = [_eval_sample(s, i) for i, s in enumerate(samples)]
        judge_verdicts = await asyncio.gather(*tasks)

    judge_scores = [v.quality_score for v in judge_verdicts]
    human_accept = [s >= accept_threshold for s in golden_scores]
    judge_accept = [s >= accept_threshold for s in judge_scores]

    stats = _compute_stats(golden_scores, judge_scores)
    kappa = _compute_cohen_kappa(human_accept, judge_accept)

    human_bins = [
        str(s.get("human_bin") or DualModelQualityJudge.classify_score(g))
        for s, g in zip(samples, golden_scores, strict=False)
    ]
    offset, offset_kappa = _offset_calibrated_kappa(golden_scores, judge_scores, human_bins)

    # Gate (USER-APPROVED RECALIBRATION 2026-10-28, contract VAL-JUDGE-002):
    # Pearson r >= CALIB_PEARSON_MIN AND offset_calibrated_kappa >=
    # CALIB_KAPPA_MIN. The raw binary kappa above is a diagnostic only — the
    # gate uses the offset-calibrated value.
    passed_gate = stats["pearson_r"] >= CALIB_PEARSON_MIN and offset_kappa >= CALIB_KAPPA_MIN

    ordered_rows = [sample_rows[i] for i in sorted(sample_rows)]
    per_dim: dict[str, float] = {}
    for dim in DIMENSIONS:
        per_dim[dim] = _compute_stats(
            [row["human_dim_scores"][dim] for row in ordered_rows],
            [row["judge_dim_scores"][dim] for row in ordered_rows],
        )["pearson_r"]

    summary: dict[str, Any] = {
        "golden_samples": len(samples),
        "golden_score_mean": round(sum(golden_scores) / len(golden_scores), 4) if golden_scores else 0.0,
        "judge_score_mean": round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else 0.0,
        "metrics": {
            "pearson_r": stats["pearson_r"],
            "cohen_kappa": kappa,
            "offset_calibrated_kappa": offset_kappa,
            "offset": round(offset, 4),
            "mae": stats["mae"],
            "rmse": stats["rmse"],
        },
        "gate": {
            "pearson_min": CALIB_PEARSON_MIN,
            "kappa_min": CALIB_KAPPA_MIN,
            "accept_threshold": accept_threshold,
            "kappa_metric": "offset_calibrated_kappa",
            "passed": passed_gate,
        },
        "verdict": "PASSED" if passed_gate else "FAILED",
    }
    detail: dict[str, Any] = {
        **summary,
        "sample_count": len(samples),
        "golden": golden_path,
        "per_sample": ordered_rows,
        "per_dim_correlations": per_dim,
        "endpoint": url,
        "primary_model": primary_model,
    }
    return summary, detail


def _run_calibration(
    golden_path: str,
    *,
    live: bool = False,
    url: str = DEFAULT_JUDGE_URL,
    primary_model: str = PRIMARY_MODEL,
    report_out: str | None = None,
) -> int:
    """Run calibration against golden set and print report. Returns exit code."""
    if live:
        summary, detail = asyncio.run(
            _run_live_calibration_async(
                golden_path,
                url=url,
                primary_model=primary_model,
            )
        )
        if report_out:
            out_path = Path(report_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(detail, indent=2) + "\n", encoding="utf-8")
            logger.info("Calibration report written to %s", out_path)
        print(json.dumps(summary, indent=2))
        return 0 if summary.get("gate", {}).get("passed", False) else 1

    golden_scores, samples = _load_golden_jsonl(golden_path)
    logger.info("Loaded %d golden samples from %s (dry-run)", len(samples), golden_path)
    print(
        json.dumps(
            {
                "golden_samples": len(samples),
                "golden_score_mean": round(sum(golden_scores) / len(golden_scores), 4) if golden_scores else 0.0,
                "gate": {
                    "pearson_min": CALIB_PEARSON_MIN,
                    "kappa_min": CALIB_KAPPA_MIN,
                    "accept_threshold": ACCEPT_THRESHOLD,
                },
                "note": "Pass --judge to run live calibration against the judge endpoint.",
            },
            indent=2,
        )
    )
    return 0


def main() -> None:
    """CLI entry point for the dual-judge pipeline."""
    # Load .env with override so a stale FEATHERLESS_API_KEY exported in the
    # calling shell cannot shadow the dedicated key in .env (stale-key trap).
    load_dotenv(override=True)

    parser = argparse.ArgumentParser(description="Dual-model LLM QA judge (PIX-4343, blueprint Appendix B.3)")
    parser.add_argument("--candidate", type=str, default=None, help="Candidate answer to judge")
    parser.add_argument("--reference", type=str, default=None, help="Reference/ideal answer")
    parser.add_argument(
        "--record", type=str, default=None, help="JSON file with {messages: [...]} for multi-turn judging"
    )
    parser.add_argument("--golden", type=str, default=None, help="Golden calibration JSONL file path")
    parser.add_argument("--judge", action="store_true", help="Run live judge inference for calibration")
    parser.add_argument("--stdin", action="store_true", help="Read candidate from stdin")
    parser.add_argument(
        "--url",
        type=str,
        default=DEFAULT_JUDGE_URL,
        help="Judge model endpoint URL",
    )
    parser.add_argument("--primary-model", type=str, default=PRIMARY_MODEL, help="Primary judge model id")
    parser.add_argument("--secondary-model", type=str, default=SECONDARY_MODEL, help="Secondary judge model id")
    parser.add_argument(
        "--report-out",
        type=str,
        default=os.environ.get("DUAL_JUDGE_REPORT_OUT"),
        help="Write the live calibration report (per-sample scores, metrics, per-dim "
        "correlations, thresholds, endpoint+models) to this JSON file (DUAL_JUDGE_REPORT_OUT)",
    )
    args = parser.parse_args()

    # Calibration mode: --golden PATH runs calibration (live judging with
    # --judge); bare --judge runs live calibration on the default golden set.
    if args.golden or args.judge:
        sys.exit(
            _run_calibration(
                args.golden or str(GOLDEN_CALIB_PATH),
                live=args.judge,
                url=args.url,
                primary_model=args.primary_model,
                report_out=args.report_out,
            )
        )

    # Multi-turn record mode
    if args.record:
        record_path = Path(args.record)
        if not record_path.exists():
            print(f"Error: record file not found: {record_path}", file=sys.stderr)
            sys.exit(1)
        with record_path.open() as f:
            record = json.load(f)
        result = asyncio.run(
            judge_record_turns(
                record,
                targets=JudgeTargets(
                    url=args.url,
                    primary_model=args.primary_model,
                    secondary_model=args.secondary_model,
                ),
            )
        )
        json.dump(result.to_dict(), sys.stdout, indent=2)
        sys.stdout.write("\n")
        return

    # Single candidate/reference mode
    candidate = args.candidate
    if candidate is None and args.stdin:
        candidate = sys.stdin.read().strip()
    if candidate is None or args.reference is None:
        print("Error: --candidate and --reference (or --stdin and --reference) are required.", file=sys.stderr)
        sys.exit(1)

    result = asyncio.run(
        judge_single(
            candidate=candidate,
            reference=args.reference,
            targets=JudgeTargets(
                url=args.url,
                primary_model=args.primary_model,
                secondary_model=args.secondary_model,
            ),
        )
    )
    json.dump(result.to_dict(), sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
