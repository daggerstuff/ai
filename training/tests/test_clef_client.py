"""Tests for the clef REST client: config resolution, schema validation, and transport."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from training import clef_client as cc

ENV_BASE = {
    "CLOUDFLARE_ACCOUNT_ID": "acct-1",
    "CLOUDFLARE_WORKERS_AI_API_KEY": "wa-token",
    "CLOUDFLARE_API_TOKEN": "r2-token",
}


# ---------------------------------------------------------------------------
# resolve_clef_config
# ---------------------------------------------------------------------------


def test_resolve_prefers_workers_ai_key_over_generic_token() -> None:
    cfg = cc.resolve_clef_config(ENV_BASE)
    assert cfg.api_token == "wa-token"  # not the R2-repurposed CLOUDFLARE_API_TOKEN
    assert cfg.model == "clef"
    assert cfg.url.endswith("/accounts/acct-1/ai/run/@cf/cloudflare/clef")


def test_resolve_missing_account_raises() -> None:
    env = {k: v for k, v in ENV_BASE.items() if k != "CLOUDFLARE_ACCOUNT_ID"}
    with pytest.raises(ValueError, match="CLOUDFLARE_ACCOUNT_ID"):
        cc.resolve_clef_config(env)


def test_resolve_missing_all_tokens_raises() -> None:
    env = {"CLOUDFLARE_ACCOUNT_ID": "acct-1"}
    with pytest.raises(ValueError, match="Workers AI token"):
        cc.resolve_clef_config(env)


def test_resolve_falls_back_to_generic_token_when_no_dedicated_key() -> None:
    env = {"CLOUDFLARE_ACCOUNT_ID": "acct-1", "CLOUDFLARE_API_TOKEN": "only-token"}
    cfg = cc.resolve_clef_config(env)
    assert cfg.api_token == "only-token"


def test_resolve_rejects_unknown_model() -> None:
    env = {**ENV_BASE, "CLEF_MODEL": "not-a-model"}
    with pytest.raises(ValueError, match="CLEF_MODEL"):
        cc.resolve_clef_config(env)


# ---------------------------------------------------------------------------
# validate_questions
# ---------------------------------------------------------------------------


def _valid_questions() -> dict[str, Any]:
    return {
        "noul_q": {"type": "noul", "instructions": "Urgent?"},
        "choice_q": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "payments", "technical": "outages"},
        },
        "score_q": {
            "type": "score",
            "instructions": "Severity?",
            "criteria": ["low", "mid", "high"],
        },
    }


def test_validate_accepts_well_formed_questions() -> None:
    cc.validate_questions(_valid_questions())  # must not raise


def test_validate_rejects_empty_or_oversize() -> None:
    with pytest.raises(ValueError, match="1-64"):
        cc.validate_questions({})
    with pytest.raises(ValueError, match="1-64"):
        cc.validate_questions({f"q{i}": {"type": "noul", "instructions": "x"} for i in range(65)})


def test_validate_rejects_bad_id_and_missing_instructions() -> None:
    with pytest.raises(ValueError, match="invalid question id"):
        cc.validate_questions({"bad id!": {"type": "noul", "instructions": "x"}})
    with pytest.raises(ValueError, match="instructions"):
        cc.validate_questions({"q": {"type": "noul", "instructions": "   "}})


def test_validate_rejects_choice_with_too_few_criteria() -> None:
    q = {"q": {"type": "choice", "instructions": "x", "criteria": {"only": "one"}}}
    with pytest.raises(ValueError, match="criteria"):
        cc.validate_questions(q)


def test_validate_rejects_unknown_type() -> None:
    with pytest.raises(ValueError, match="invalid type"):
        cc.validate_questions({"q": {"type": "text", "instructions": "x"}})


# ---------------------------------------------------------------------------
# answer helpers
# ---------------------------------------------------------------------------


def test_answer_helpers() -> None:
    answers = {
        "noul_q": {"type": "noul", "noul": 0.9},
        "choice_q": {
            "type": "choice",
            "choice": "billing",
            "probabilities": {"billing": 0.9, "technical": 0.1},
            "confidence": 0.9,
        },
        "score_q": {"type": "score", "score": 1.2, "legend": {}, "probabilities": {}, "confidence": 0.8},
    }
    assert cc.noul_prob(answers, "noul_q") == pytest.approx(0.9)
    assert cc.choice_of(answers, "choice_q") == "billing"
    assert cc.score_of(answers, "score_q") == pytest.approx(1.2)
    assert cc.noul_prob(answers, "missing") is None
    assert cc.choice_of(answers, "missing") is None
    assert cc.score_of(answers, "missing") is None


# ---------------------------------------------------------------------------
# clef_run transport
# ---------------------------------------------------------------------------


def _mock_post(status: int, body: str, *, attempts: int = 1) -> tuple[MagicMock, MagicMock]:
    """Return (session_mock, post_mock) where post is an async context manager."""
    response = MagicMock()
    response.status = status
    response.text = AsyncMock(return_value=body)
    response.__aenter__ = AsyncMock(return_value=response)
    response.__aexit__ = AsyncMock(return_value=False)
    post = MagicMock()
    post.side_effect = [response] * attempts
    session = MagicMock()
    session.post = post
    return session, post


def _config() -> cc.ClefConfig:
    return cc.ClefConfig(account_id="acct-1", api_token="tok")


AUTH_STATUS = 401
RETRY_RECOVER_CALLS = 2  # one 429 + one 200 in the retry-recovery test


@pytest.mark.asyncio
async def test_clef_run_unwraps_result_envelope(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run endpoint wraps model output in {"result": {...}} -- callers must see the inner shape."""
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    inner = {
        "model": "clef",
        "answers": {"q": {"type": "noul", "noul": 0.5}},
        "usage": {"input_tokens": 10, "output_tokens": 0},
    }
    session, _ = _mock_post(200, json.dumps({"result": inner}))
    data = await cc.clef_run(session, _config(), "state", _valid_questions())
    assert data["answers"]["q"]["noul"] == pytest.approx(0.5)
    assert data["usage"]["input_tokens"] == pytest.approx(10)


@pytest.mark.asyncio
async def test_clef_run_auth_error_raises_immediately(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    session, post = _mock_post(AUTH_STATUS, '{"success":false,"errors":[{"message":"bad token"}]}')
    with pytest.raises(cc.ClefError) as ei:
        await cc.clef_run(session, _config(), "state", _valid_questions())
    assert ei.value.status == AUTH_STATUS
    assert post.call_count == 1  # no retries on config errors


@pytest.mark.asyncio
async def test_clef_run_retries_429_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    ok = {
        "model": "clef",
        "answers": {"q": {"type": "noul", "noul": 0.7}},
        "usage": {"input_tokens": 1, "output_tokens": 0},
    }
    resp429 = MagicMock()
    resp429.status = 429
    resp429.text = AsyncMock(return_value="rate limited")
    resp429.__aenter__ = AsyncMock(return_value=resp429)
    resp429.__aexit__ = AsyncMock(return_value=False)
    resp200 = MagicMock()
    resp200.status = 200
    resp200.text = AsyncMock(return_value=json.dumps(ok))
    resp200.__aenter__ = AsyncMock(return_value=resp200)
    resp200.__aexit__ = AsyncMock(return_value=False)
    post = MagicMock()
    post.side_effect = [resp429, resp200]
    session = MagicMock()
    session.post = post
    data = await cc.clef_run(session, _config(), "state", _valid_questions())
    assert data["answers"]["q"]["noul"] == pytest.approx(0.7)
    assert post.call_count == RETRY_RECOVER_CALLS


@pytest.mark.asyncio
async def test_clef_run_gives_up_and_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    session, post = _mock_post(500, "boom", attempts=cc.DEFAULT_MAX_RETRIES)
    with pytest.raises(cc.ClefError, match="http_500"):
        await cc.clef_run(session, _config(), "state", _valid_questions())
    assert post.call_count == cc.DEFAULT_MAX_RETRIES


@pytest.mark.asyncio
async def test_clef_run_rejects_200_without_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    session, _ = _mock_post(200, '{"model":"clef"}', attempts=cc.DEFAULT_MAX_RETRIES)
    with pytest.raises(cc.ClefError, match="missing 'answers'"):
        await cc.clef_run(session, _config(), "state", _valid_questions())
