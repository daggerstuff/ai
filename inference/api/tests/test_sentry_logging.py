"""Tests for ai.inference.api.sentry_logging."""

from __future__ import annotations

import os
from unittest.mock import MagicMock, patch

import pytest

from ai.inference.api import sentry_logging


@pytest.fixture(autouse=True)
def _reset_sentry_state() -> None:
    sentry_logging._SentryState.initialized = False


def test_ai_disable_sentry_is_enabled_in_pytest() -> None:
    assert os.environ.get("AI_DISABLE_SENTRY") == "1"


@pytest.mark.parametrize("flag", ["1", "true", "YES", " on "])
def test_initialize_sentry_logging_skips_when_disabled(flag: str) -> None:
    fake_sdk = MagicMock()
    with (
        patch.object(sentry_logging, "sentry_sdk", fake_sdk),
        patch.dict(
            os.environ,
            {"AI_DISABLE_SENTRY": flag, "SENTRY_DSN": "https://examplePublicKey@o0.ingest.sentry.io/0"},
            clear=False,
        ),
    ):
        assert sentry_logging.initialize_sentry_logging(service_name="pixel-inference-service") is False
    fake_sdk.init.assert_not_called()
    assert sentry_logging._SentryState.initialized is False


def test_initialize_sentry_logging_skips_when_dsn_missing() -> None:
    fake_sdk = MagicMock()
    with (
        patch.object(sentry_logging, "sentry_sdk", fake_sdk),
        patch.dict(
            os.environ,
            {
                "AI_DISABLE_SENTRY": "",
                "SENTRY_DSN": "",
                "PUBLIC_SENTRY_DSN": "",
                "SENTRY_PUBLIC_DSN": "",
                "VITE_SENTRY_DSN": "",
            },
            clear=False,
        ),
    ):
        assert sentry_logging.initialize_sentry_logging(service_name="pixel-inference-service") is False
    fake_sdk.init.assert_not_called()


def test_initialize_sentry_logging_initializes_once_when_enabled() -> None:
    fake_sdk = MagicMock()
    dsn = "https://examplePublicKey@o0.ingest.sentry.io/0"
    with (
        patch.object(sentry_logging, "sentry_sdk", fake_sdk),
        patch.dict(
            os.environ,
            {"AI_DISABLE_SENTRY": "0", "SENTRY_DSN": dsn, "SENTRY_ENVIRONMENT": "production"},
            clear=False,
        ),
    ):
        assert sentry_logging.initialize_sentry_logging(service_name="pixel-inference-service") is True
        assert sentry_logging.initialize_sentry_logging(service_name="pixel-inference-service") is True
    fake_sdk.init.assert_called_once()
    assert fake_sdk.init.call_args.kwargs["dsn"] == dsn
    assert fake_sdk.init.call_args.kwargs["server_name"] == "pixel-inference-service"
    assert fake_sdk.init.call_args.kwargs["environment"] == "production"
    assert fake_sdk.init.call_args.kwargs["send_default_pii"] is False
