"""The generated dashboard alerts answer from the conversations database.

Each alert script passes one --check-* flag; the module behind it must report a
threshold breach with exit 1, a healthy reading with exit 0, and an evaluation it
cannot perform with exit 2 — never a silent success.
"""

from __future__ import annotations

import importlib.util
import re
import sqlite3
import sys
import types
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[2] / "qa" / "reports" / "operational_dashboard_alerts.py"
GENERATOR_PATH = MODULE_PATH.with_name("operational_dashboard_system.py")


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


@pytest.fixture
def dashboard_generator(monkeypatch):
    # matplotlib is not installed in the test environment; the generator only
    # imports it for chart rendering, not for writing scripts.
    matplotlib = types.ModuleType("matplotlib")
    pyplot = types.ModuleType("matplotlib.pyplot")
    matplotlib.pyplot = pyplot
    monkeypatch.setitem(sys.modules, "matplotlib", matplotlib)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", pyplot)
    monkeypatch.syspath_prepend(str(GENERATOR_PATH.parent))

    spec = importlib.util.spec_from_file_location("operational_dashboard_system", GENERATOR_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    monkeypatch.setitem(sys.modules, "operational_dashboard_system", module)
    spec.loader.exec_module(module)
    return module


def test_generated_dashboard_scripts_resolve_ai_root_from_script_location(dashboard_generator, tmp_path):
    system = object.__new__(dashboard_generator.OperationalDashboardSystem)
    system.dashboard_dir = str(tmp_path)

    generated = {
        "scripts/generate_daily_report.sh": system._create_scheduling_scripts({"daily_report": {"frequency": "daily"}})[
            "daily_report"
        ],
        "alerts/check_data_anomalies.sh": system._create_alert_scripts(
            {"data_anomalies": {"threshold": "anomaly_score > 0.8", "severity": "low"}}
        )["data_anomalies"],
        "exports/export_csv_exports.sh": system._create_export_scripts(
            {"csv_exports": {"format": "csv", "use_case": "data_sharing"}}
        )["csv_exports"],
    }

    ai_root = GENERATOR_PATH.parents[2]
    source = GENERATOR_PATH.read_text()
    assert "monitoring/operational_dashboard_system.py" not in source
    assert "$(git rev-parse --show-toplevel)/ai" not in source

    for relative_path, script_path in generated.items():
        content = Path(script_path).read_text()
        assert 'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"' in content
        assert "monitoring/operational_dashboard_system.py" not in content
        assert "git rev-parse --show-toplevel" not in content
        assert "uv run qa/reports/operational_dashboard_system.py --" in content

        match = re.search(r'^cd "\$\{SCRIPT_DIR\}/([^"]+)"$', content, re.MULTILINE)
        assert match is not None
        script_dir = ai_root / "monitoring" / "dashboards" / Path(relative_path).parent
        assert (script_dir / match.group(1)).resolve() == ai_root

        checked_in = ai_root / "monitoring" / "dashboards" / relative_path
        assert content == checked_in.read_text()
