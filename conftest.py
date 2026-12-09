"""Pytest configuration shared by `ai/` tests.

Disable optional safety ML model loading by default during test runs so that
imports remain stable when optional ML dependencies are unavailable or broken.
"""

import os

import pytest

os.environ.setdefault("AI_DISABLE_SAFETY_ML_MODELS", "1")
os.environ.setdefault("BIAS_DETECTION_DISABLE_SENTRY", "1")

_SESSION_ENV = dict(os.environ)


@pytest.fixture(autouse=True)
def _restore_session_environ():
    """Reset ``os.environ`` to the session-start snapshot before each test.

    Several training scripts call ``load_dotenv(..., override=True)`` at module
    import time, so collecting their test modules leaks variables such as
    ``NF_BACKEND`` from a developer's local ``.env`` into the rest of the pytest
    process and breaks unrelated tests that resolve backends at runtime.
    """
    # PYTEST_CURRENT_TEST is managed by pytest itself per phase; wiping it
    # breaks teardown bookkeeping (KeyError) for fixtures that snapshot
    # os.environ during setup, e.g. patch.dict(os.environ).
    current_test = os.environ.get("PYTEST_CURRENT_TEST")
    os.environ.clear()
    os.environ.update(_SESSION_ENV)
    if current_test is not None:
        os.environ["PYTEST_CURRENT_TEST"] = current_test


# Tests excluded from collection because they cannot run in-process. The earlier
# list held files that only failed on missing ai.tools imports; those now import
# and pass, so they are back in the suite. What remains needs a live HTTP server:
collect_ignore = [
    "qa/testing/api/test_api_comprehensive.py",
]
