"""Alert checks behind the generated dashboard scripts.

Each script under ``monitoring/dashboards/alerts`` passes one ``--check-*`` flag;
the check reads the conversations database and answers 0 (healthy), 1 (threshold
breached) or 2 (cannot evaluate: no database, no schema, or no rows in the
window). The module is deliberately stdlib-only so the checks stay testable where
the dashboard's plotting stack is not installed.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

# The conversations database the checks read. It is a build artifact of the
# checkout, so it resolves from this file rather than the working directory.
CONVERSATIONS_DB = Path(__file__).resolve().parents[2] / "database" / "conversations.db"

# The thresholds the generated scripts document in their headers.
QUALITY_FLOOR = 40.0
ERROR_RATE_CEILING = 0.05
ANOMALY_CEILING = 0.8
LATENCY_CEILING_SECONDS = 10.0
MIN_HISTORY_DAYS = 2
# A floor for the baseline deviation: overall_quality is normalized, so a
# spread under this is noise and would otherwise divide by a value near zero.
MIN_BASELINE_SIGMA = 0.01


ALERT_CHECKS = (
    "--check-data-anomalies",
    "--check-quality-degradation",
    "--check-processing-errors",
    "--check-system-performance",
)


# The conversations database the checks read. It is a build artifact of this
# checkout, so it resolves from the script rather than the working directory.
CONVERSATIONS_DB = Path(__file__).resolve().parents[2] / "database" / "conversations.db"

# Each generated alert script passes one flag; the check behind it reads the
# conversations tables and answers 0 (healthy), 1 (threshold breached) or 2
# (cannot evaluate: no database, no schema, or no rows in the window).


def _quality_degradation(conn: sqlite3.Connection) -> tuple[float, bool, str]:
    row = conn.execute(
        "SELECT AVG(overall_quality) FROM conversation_quality WHERE validation_date >= datetime(?, ?)",
        ("now", "-7 days"),
    ).fetchone()
    if not row or row[0] is None:
        raise LookupError("no quality rows in the last 7 days")
    stored = float(row[0])
    # overall_quality is stored normalized (0-1); the alert documents a 0-100 floor.
    value = stored * 100
    return value, value < QUALITY_FLOOR, f"mean overall_quality {value:.2f} (breach below {QUALITY_FLOOR:g})"


def _processing_errors(conn: sqlite3.Connection) -> tuple[float, bool, str]:
    row = conn.execute(
        "SELECT COUNT(*), SUM(CASE WHEN processing_status IN (?, ?, ?) THEN 1 ELSE 0 END) "
        "FROM conversations WHERE created_at >= datetime(?, ?)",
        ("rejected", "failed", "error", "now", "-1 day"),
    ).fetchone()
    if not row or not row[0]:
        raise LookupError("no conversations in the last 24 hours")
    total, failed = int(row[0]), int(row[1] or 0)
    value = failed / total
    return value, value > ERROR_RATE_CEILING, f"error rate {value:.3%} of {total} conversations (breach above 5%)"


def _data_anomalies(conn: sqlite3.Connection) -> tuple[float, bool, str]:
    rows = conn.execute(
        "SELECT date(validation_date) AS day, AVG(overall_quality) FROM conversation_quality "
        "WHERE validation_date >= datetime(?, ?) GROUP BY day ORDER BY day",
        ("now", "-14 days"),
    ).fetchall()
    if len(rows) < MIN_HISTORY_DAYS:
        raise LookupError("fewer than two days of quality history")
    baseline = [float(row[1]) for row in rows[:-1] if row[1] is not None]
    if not baseline or rows[-1][1] is None:
        raise LookupError("a daily quality average is missing from the history window")
    latest = float(rows[-1][1])
    mean = sum(baseline) / len(baseline)
    variance = sum((value - mean) ** 2 for value in baseline) / len(baseline)
    deviation = max(variance**0.5, MIN_BASELINE_SIGMA)
    score = abs(latest - mean) / deviation
    return (
        score,
        score > ANOMALY_CEILING,
        f"latest daily mean {latest:.2f} sits {score:.2f} sigma from the 13-day baseline (breach above 0.8)",
    )


def _system_performance(conn: sqlite3.Connection) -> tuple[float, bool, str]:
    row = conn.execute(
        "SELECT AVG((julianday(processed_at) - julianday(created_at)) * 86400.0) "
        "FROM conversations WHERE processed_at IS NOT NULL AND created_at >= datetime(?, ?)",
        ("now", "-1 day"),
    ).fetchone()
    if not row or row[0] is None:
        raise LookupError("no processed conversations in the last 24 hours")
    value = float(row[0])
    return value, value > LATENCY_CEILING_SECONDS, f"mean processing latency {value:.1f}s (breach above 10s)"


ALERT_IMPLS = {
    "--check-data-anomalies": _data_anomalies,
    "--check-quality-degradation": _quality_degradation,
    "--check-processing-errors": _processing_errors,
    "--check-system-performance": _system_performance,
}


def run_alert_check(flag: str) -> int:
    """Run one alert check and return its exit code."""
    db_path = Path(os.environ.get("CONVERSATIONS_DB", str(CONVERSATIONS_DB)))
    if not db_path.is_file():
        print(f"{flag}: cannot evaluate, no conversations database at {db_path}", file=sys.stderr)
        return 2
    try:
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as conn:
            _value, breached, detail = ALERT_IMPLS[flag](conn)
    except (sqlite3.Error, LookupError) as exc:
        print(f"{flag}: cannot evaluate, {exc}", file=sys.stderr)
        return 2
    print(f"{flag}: {'BREACH' if breached else 'ok'}, {detail}", file=sys.stderr if breached else sys.stdout)
    return 1 if breached else 0
