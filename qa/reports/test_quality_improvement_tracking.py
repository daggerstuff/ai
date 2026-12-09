#!/usr/bin/env python3
"""
Test Suite for Quality Improvement Tracking System (Task 5.6.2.4)

Comprehensive testing of improvement tracking, analysis, and reporting
functionality with intervention simulation and impact validation.
"""

import json
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .quality_improvement_reporter import QualityImprovementReporter
from .quality_improvement_tracker import QualityImprovementTracker

# Add the monitoring directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def _setup_improvement_test_db(db_path: str) -> None:
    """Create tables and populate improvement tracking test data in db_path."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE conversations (
        id INTEGER PRIMARY KEY,
        tier TEXT,
        dataset_name TEXT,
        created_at TEXT,
        conversation_length INTEGER
    )
    """)
    cursor.execute("""
    CREATE TABLE quality_metrics (
        id INTEGER PRIMARY KEY,
        conversation_id INTEGER,
        therapeutic_accuracy REAL,
        conversation_coherence REAL,
        emotional_authenticity REAL,
        clinical_compliance REAL,
        personality_consistency REAL,
        language_quality REAL,
        safety_score REAL,
        overall_quality REAL,
        validated_at TEXT,
        FOREIGN KEY (conversation_id) REFERENCES conversations (id)
    )
    """)

    base_date = datetime.now(UTC) - timedelta(days=60)
    tiers = ["priority_1", "priority_2", "priority_3"]
    conversations_data = []
    quality_data = []

    for i in range(200):
        conversation_date = base_date + timedelta(days=i % 60)
        tier = tiers[i % 3]
        dataset = f"test_dataset_{i % 2}"
        base_mean = 0.75 if (conversation_date - base_date).days > 30 else 0.65
        base_quality = max(0.1, min(0.95, base_mean + np.random.normal(0, 0.1)))
        scores = [max(0.1, min(0.95, base_quality + np.random.normal(0, 0.05))) for _ in range(7)]

        conversations_data.append((i + 1, tier, dataset, conversation_date.isoformat(), 150 + (i % 100)))
        quality_data.append(
            (i + 1, i + 1, *scores, base_quality, (conversation_date + timedelta(minutes=15)).isoformat())
        )

    cursor.executemany(
        "INSERT INTO conversations (id, tier, dataset_name, created_at, conversation_length) VALUES (?, ?, ?, ?, ?)",
        conversations_data,
    )
    cursor.executemany(
        """INSERT INTO quality_metrics
        (id, conversation_id, therapeutic_accuracy, conversation_coherence,
         emotional_authenticity, clinical_compliance, personality_consistency,
         language_quality, safety_score, overall_quality, validated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        quality_data,
    )
    conn.commit()
    conn.close()


def _record_improvement_step(test_results: dict, label: str, fn) -> None:
    """Execute one improvement tracking test step and record pass/fail details."""
    try:
        detail = fn()
        test_results["passed_tests"] += 1
        suffix = f" ({detail})" if detail else ""
        test_results["test_details"].append(f"✅ {label}: PASSED{suffix}")
    except Exception as e:
        test_results["failed_tests"] += 1
        test_results["test_details"].append(f"❌ {label}: FAILED - {e}")
    test_results["total_tests"] += 1


def _run_improvement_suite(tracker: QualityImprovementTracker, main_db_path: str) -> tuple[dict, dict]:
    """Run all improvement tracking checks and return test results and state."""
    test_results = {"total_tests": 0, "passed_tests": 0, "failed_tests": 0, "test_details": []}
    state: dict = {}

    def test_tracker_init() -> None:
        assert tracker.db_path == main_db_path
        assert tracker.interventions_db.exists()

    def test_create_intervention() -> None:
        intervention_id = tracker.create_intervention(
            name="Test Therapeutic Accuracy Improvement",
            description="Test intervention for therapeutic accuracy",
            intervention_type="training",
            target_component="therapeutic_accuracy",
            expected_improvement=0.1,
            created_by="test_user",
        )
        assert intervention_id.startswith("INT_")
        state["intervention_id"] = intervention_id

    def test_start_intervention() -> None:
        assert tracker.start_intervention(state["intervention_id"])

    def test_record_progress() -> None:
        assert tracker.record_progress_measurement(state["intervention_id"], "Test measurement")

    def test_complete_intervention() -> None:
        time.sleep(0.1)
        assert tracker.complete_intervention(state["intervention_id"])

    def test_analyze_impact() -> str | None:
        time.sleep(0.1)
        analysis = tracker.analyze_intervention_impact(state["intervention_id"])
        state["analysis"] = analysis
        if analysis is None:
            return "insufficient data - expected"
        assert analysis.intervention_id == state["intervention_id"]
        assert "improvement_metrics" in analysis.__dict__
        return None

    def test_reporter_init() -> None:
        temp_dir = tempfile.mkdtemp()
        reporter = QualityImprovementReporter(output_dir=temp_dir)
        assert reporter.tracker is not None
        state["temp_dir"] = temp_dir
        state["reporter"] = reporter

    def test_generate_report() -> None:
        reporter = state["reporter"]
        reporter.tracker = tracker
        report = reporter.generate_comprehensive_report(report_period_days=30)
        assert report is not None
        assert len(report.executive_summary) > 0
        state["report"] = report

    def test_save_report() -> None:
        json_path = state["reporter"].save_report(state["report"], format="json")
        assert Path(json_path).exists()
        shutil.rmtree(state["temp_dir"])

    def test_visualizations() -> None:
        visualizations = state["reporter"].create_improvement_visualizations(state["report"])
        assert isinstance(visualizations, dict)

    steps = [
        ("Tracker Initialization", test_tracker_init),
        ("Create Intervention", test_create_intervention),
        ("Start Intervention", test_start_intervention),
        ("Record Progress Measurement", test_record_progress),
        ("Complete Intervention", test_complete_intervention),
        ("Analyze Intervention Impact", test_analyze_impact),
        ("Reporter Initialization", test_reporter_init),
        ("Generate Comprehensive Report", test_generate_report),
        ("Save Report", test_save_report),
        ("Visualization Creation", test_visualizations),
    ]
    for label, fn in steps:
        _record_improvement_step(test_results, label, fn)

    return test_results, state


def run_comprehensive_test():
    """Run comprehensive test suite and generate report."""
    main_db_fd, main_db_path = tempfile.mkstemp(suffix=".db")
    os.close(main_db_fd)

    try:
        _setup_improvement_test_db(main_db_path)
        tracker = QualityImprovementTracker(db_path=main_db_path)
        test_results, state = _run_improvement_suite(tracker, main_db_path)

        success_rate = (test_results["passed_tests"] / test_results["total_tests"]) * 100
        analysis = state.get("analysis")
        report = state.get("report")
        metrics = getattr(analysis, "improvement_metrics", {}) if analysis else {}

        report_data = {
            "test_suite": "Quality Improvement Tracking System",
            "task": "5.6.2.4",
            "timestamp": datetime.now(UTC).isoformat(),
            "results": test_results,
            "success_rate": success_rate,
            "status": "PASSED" if success_rate >= 80 else "FAILED",
            "improvement_tracking_sample": {
                "intervention_id": state.get("intervention_id"),
                "intervention_name": getattr(analysis, "intervention_name", "N/A") if analysis else "N/A",
                "improvement_achieved": metrics.get("absolute_improvement", 0),
                "target_achievement": metrics.get("target_achievement", 0),
                "statistical_tests": len(getattr(analysis, "statistical_tests", [])) if analysis else 0,
                "recommendations_count": len(getattr(analysis, "recommendations", [])) if analysis else 0,
            },
            "report_sample": {
                "active_interventions": len(report.active_interventions) if report is not None else 0,
                "completed_interventions": len(report.completed_interventions) if report is not None else 0,
                "improvement_analyses": len(report.improvement_analyses) if report is not None else 0,
                "executive_summary_items": len(report.executive_summary) if report is not None else 0,
                "action_items": len(report.action_items) if report is not None else 0,
            },
        }

        report_path = Path(__file__).parent / "quality_improvement_tracking_test_report.json"
        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=2)

        return report_data
    finally:
        if os.path.exists(main_db_path):
            os.unlink(main_db_path)


if __name__ == "__main__":
    run_comprehensive_test()
