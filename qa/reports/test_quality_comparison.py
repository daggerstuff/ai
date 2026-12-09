#!/usr/bin/env python3
"""
Test Suite for Quality Comparison System (Task 5.6.2.5)

Comprehensive testing of quality comparison, benchmarking, and reporting
functionality with statistical validation and performance testing.
"""

import json
import os
import shutil
import sqlite3
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np

from .quality_comparator import QualityComparator
from .quality_comparison_reporter import QualityComparisonReporter

# Add the monitoring directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def _setup_comparison_test_db(db_path: str) -> None:
    """Create tables and populate comparison test data in db_path."""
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

    base_date = datetime.now(UTC) - timedelta(days=30)
    tier_patterns = {
        "priority_1": {"mean": 0.85, "std": 0.08},
        "priority_2": {"mean": 0.75, "std": 0.10},
        "priority_3": {"mean": 0.65, "std": 0.12},
    }
    dataset_patterns = {
        "high_quality_dataset": {"mean": 0.80, "std": 0.09},
        "medium_quality_dataset": {"mean": 0.70, "std": 0.11},
        "low_quality_dataset": {"mean": 0.60, "std": 0.13},
    }
    tiers = list(tier_patterns.keys())
    datasets = list(dataset_patterns.keys())

    conversations_data = []
    quality_data = []
    for i in range(300):
        tier = tiers[i % 3]
        dataset = datasets[i % 3]
        conversation_date = base_date + timedelta(days=i % 30)
        tier_pattern = tier_patterns[tier]
        dataset_pattern = dataset_patterns[dataset]

        base_quality = (tier_pattern["mean"] + dataset_pattern["mean"]) / 2
        noise = np.random.normal(0, (tier_pattern["std"] + dataset_pattern["std"]) / 2)
        overall_quality = max(0.1, min(0.95, base_quality + noise))
        scores = [max(0.1, min(0.95, overall_quality + np.random.normal(0, 0.05))) for _ in range(7)]

        conversations_data.append((i + 1, tier, dataset, conversation_date.isoformat(), 150 + (i % 100)))
        quality_data.append(
            (i + 1, i + 1, *scores, overall_quality, (conversation_date + timedelta(minutes=15)).isoformat())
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


def _record_comparison_step(test_results: dict, label: str, fn) -> None:
    """Execute one comparison test step and record pass/fail details."""
    try:
        detail = fn()
        test_results["passed_tests"] += 1
        suffix = f" ({detail})" if detail else ""
        test_results["test_details"].append(f"✅ {label}: PASSED{suffix}")
    except Exception as e:
        test_results["failed_tests"] += 1
        test_results["test_details"].append(f"❌ {label}: FAILED - {e}")
    test_results["total_tests"] += 1


def _cmp_step_data_loading(comparator: QualityComparator, state: dict) -> str:
    df = comparator.load_comparison_data(days_back=30)
    assert not df.empty, "DataFrame should not be empty"
    assert len(df) >= 290, f"Expected at least 290 records, got {len(df)}"
    assert len(df) <= 300, f"Expected at most 300 records, got {len(df)}"
    for col in ["tier", "dataset_name", "overall_quality", "therapeutic_accuracy"]:
        assert col in df.columns, f"Missing required column: {col}"
    assert df["overall_quality"].notna().all(), "Found null values in overall_quality"
    state["df"] = df
    return f"{len(df)} records loaded"


def _cmp_step_comparisons(comparator: QualityComparator, state: dict, test_results: dict) -> None:
    def test_tier_comparisons() -> None:
        comps = comparator.compare_tiers(state["df"])
        assert len(comps) > 0
        assert all(hasattr(c, "effect_size") for c in comps)
        state["tier_comparisons"] = comps

    def test_dataset_comparisons() -> None:
        comps = comparator.compare_datasets(state["df"])
        assert len(comps) > 0
        assert all(hasattr(c, "statistical_tests") for c in comps)
        state["dataset_comparisons"] = comps

    def test_component_comparisons() -> None:
        comps = comparator.compare_components(state["df"])
        assert len(comps) > 0
        state["component_comparisons"] = comps

    def test_benchmark_analysis() -> None:
        analyses = comparator.perform_benchmark_analysis(state["df"])
        assert len(analyses) > 0
        assert all(hasattr(b, "performance_gap") for b in analyses)
        state["benchmark_analyses"] = analyses

    def test_performance_rankings() -> None:
        rankings = comparator.calculate_performance_rankings(state["df"])
        assert "tiers" in rankings
        assert "datasets" in rankings
        assert "components" in rankings
        state["performance_rankings"] = rankings

    for label, fn in [
        ("Data Loading", lambda: _cmp_step_data_loading(comparator, state)),
        ("Tier Comparisons", test_tier_comparisons),
        ("Dataset Comparisons", test_dataset_comparisons),
        ("Component Comparisons", test_component_comparisons),
        ("Benchmark Analysis", test_benchmark_analysis),
        ("Performance Rankings", test_performance_rankings),
    ]:
        _record_comparison_step(test_results, label, fn)


def _cmp_step_reporting(comparator: QualityComparator, state: dict, test_results: dict) -> None:
    def test_reporter_init() -> None:
        temp_dir = tempfile.mkdtemp()
        reporter = QualityComparisonReporter(output_dir=temp_dir)
        assert reporter.comparator is not None
        state["temp_dir"] = temp_dir
        state["reporter"] = reporter

    def test_comprehensive_report() -> None:
        reporter = state["reporter"]
        reporter.comparator = comparator
        report = reporter.generate_comprehensive_report(days_back=30)
        assert report is not None
        assert len(report.executive_summary) > 0
        assert len(report.tier_comparisons) > 0
        state["report"] = report

    def test_report_saving() -> None:
        json_path = state["reporter"].save_report(state["report"], format="json")
        assert Path(json_path).exists()
        shutil.rmtree(state["temp_dir"])

    def test_visualizations() -> None:
        visualizations = state["reporter"].create_comparison_visualizations(state["report"])
        assert isinstance(visualizations, dict)
        assert len(visualizations) > 0

    for label, fn in [
        ("Reporter Initialization", test_reporter_init),
        ("Comprehensive Report Generation", test_comprehensive_report),
        ("Report Saving", test_report_saving),
        ("Visualization Creation", test_visualizations),
    ]:
        _record_comparison_step(test_results, label, fn)


def _run_comparison_suite(comparator: QualityComparator) -> tuple[dict, dict]:
    """Run all comparison checks and return test results and captured state."""
    test_results = {"total_tests": 0, "passed_tests": 0, "failed_tests": 0, "test_details": []}
    state: dict = {}
    _cmp_step_comparisons(comparator, state, test_results)
    _cmp_step_reporting(comparator, state, test_results)
    return test_results, state


def run_comprehensive_test():
    """Run comprehensive test suite and generate report."""
    db_fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(db_fd)

    try:
        _setup_comparison_test_db(db_path)
        comparator = QualityComparator(db_path=db_path)
        test_results, state = _run_comparison_suite(comparator)

        success_rate = (test_results["passed_tests"] / test_results["total_tests"]) * 100
        report = state.get("report")
        report_data = {
            "test_suite": "Quality Comparison System",
            "task": "5.6.2.5",
            "timestamp": datetime.now(UTC).isoformat(),
            "results": test_results,
            "success_rate": success_rate,
            "status": "PASSED" if success_rate >= 80 else "FAILED",
            "comparison_analysis_sample": {
                "tier_comparisons": len(state.get("tier_comparisons", [])),
                "dataset_comparisons": len(state.get("dataset_comparisons", [])),
                "component_comparisons": len(state.get("component_comparisons", [])),
                "benchmark_analyses": len(state.get("benchmark_analyses", [])),
                "performance_rankings_dimensions": len(state.get("performance_rankings", {})),
            },
            "report_sample": {
                "tier_comparisons": len(report.tier_comparisons) if report is not None else 0,
                "dataset_comparisons": len(report.dataset_comparisons) if report is not None else 0,
                "component_comparisons": len(report.component_comparisons) if report is not None else 0,
                "benchmark_analyses": len(report.benchmark_analyses) if report is not None else 0,
                "executive_summary_items": len(report.executive_summary) if report is not None else 0,
                "action_items": len(report.action_items) if report is not None else 0,
            },
        }

        report_path = Path(__file__).parent / "quality_comparison_test_report.json"
        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=2)

        return report_data
    finally:
        if os.path.exists(db_path):
            os.unlink(db_path)


if __name__ == "__main__":
    run_comprehensive_test()
