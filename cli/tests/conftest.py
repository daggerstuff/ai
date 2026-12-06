"""Expose the fixtures declared in this package to pytest.

pytest only discovers fixtures from ``conftest.py``, so the ones declared in
``__init__.py`` were invisible to every module in this directory and each test
that requested one errored at setup with "fixture not found".
"""

import pytest

from cli.tests import (
    cli_runner,
    mock_auth_manager,
    mock_config,
    mock_pipeline_manager,
    mock_progress_tracker,
    temp_config_dir,
)

__all__ = [
    "cli_runner",
    "mock_auth_manager",
    "mock_config",
    "mock_pipeline_manager",
    "mock_progress_tracker",
    "temp_config_dir",
]


@pytest.fixture(autouse=True)
def _isolated_cli_config_dir(tmp_path_factory, monkeypatch):
    """Keep every CLI test off the real ``~/.pixelated-ai`` directory.

    Function-scoped on purpose: the repo-level conftest restores ``os.environ``
    to its import-time snapshot around every test, which would wipe a
    session-scoped ``PIXELATED_CONFIG_DIR`` after the first test.
    """
    config_dir = tmp_path_factory.mktemp("cli-config")
    monkeypatch.setenv("PIXELATED_CONFIG_DIR", str(config_dir))
    return config_dir
