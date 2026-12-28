"""The generated dashboard alerts answer from the conversations database.

Each alert script passes one --check-* flag; the module behind it must report a
threshold breach with exit 1, a healthy reading with exit 0, and an evaluation it
cannot perform with exit 2 — never a silent success.
"""

from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "qa" / "reports" / "operational_dashboard_alerts.py"


@pytest.fixture
def dashboard():
    spec = importlib.util.spec_from_file_location("operational_dashboard_alerts", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules["operational_dashboard_alerts"] = module
    spec.loader.exec_module(module)
    return module


# overall_quality is stored normalized (0-1), as training/build_vera_mh_golden.py writes it.
def _db(tmp_path: Path, *, quality: float, failed: int, total: int, latency_seconds: float) -> Path:
    path = tmp_path / "conversations.db"
    with sqlite3.connect(path) as conn:
        conn.execute(
            "CREATE TABLE conversations (conversation_id TEXT PRIMARY KEY, processing_status TEXT, "
            "created_at TIMESTAMP, processed_at TIMESTAMP)"
        )
        conn.execute(
            "CREATE TABLE conversation_quality (quality_id TEXT PRIMARY KEY, conversation_id TEXT, "
            "overall_quality REAL, validation_date TIMESTAMP)"
        )
        for index in range(total):
            status = "failed" if index < failed else "complete"
            conn.execute(
                "INSERT INTO conversations VALUES (?, ?, datetime('now', '-1 hour'), "
                "datetime('now', '-1 hour', '+' || ? || ' seconds'))",
                (f"c{index}", status, latency_seconds),
            )
            conn.execute(
                "INSERT INTO conversation_quality VALUES (?, ?, ?, datetime(?, ?))",
                (f"q{index}", f"c{index}", quality, "now", "-1 day"),
            )
    return path


def test_healthy_reading_exits_zero(dashboard, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONVERSATIONS_DB", str(_db(tmp_path, quality=0.62, failed=0, total=10, latency_seconds=1)))
    assert dashboard.run_alert_check("--check-quality-degradation") == 0
    assert "ok" in capsys.readouterr().out


def test_quality_breach_exits_one(dashboard, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONVERSATIONS_DB", str(_db(tmp_path, quality=0.31, failed=0, total=10, latency_seconds=1)))
    assert dashboard.run_alert_check("--check-quality-degradation") == 1
    assert "BREACH" in capsys.readouterr().err


def test_error_rate_breach_exits_one(dashboard, tmp_path, monkeypatch):
    monkeypatch.setenv("CONVERSATIONS_DB", str(_db(tmp_path, quality=0.62, failed=2, total=10, latency_seconds=1)))
    assert dashboard.run_alert_check("--check-processing-errors") == 1


def test_latency_breach_exits_one(dashboard, tmp_path, monkeypatch):
    monkeypatch.setenv("CONVERSATIONS_DB", str(_db(tmp_path, quality=0.62, failed=0, total=5, latency_seconds=30)))
    assert dashboard.run_alert_check("--check-system-performance") == 1


def test_missing_database_cannot_evaluate(dashboard, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CONVERSATIONS_DB", str(tmp_path / "absent.db"))
    assert dashboard.run_alert_check("--check-data-anomalies") == 2
    assert "cannot evaluate" in capsys.readouterr().err
