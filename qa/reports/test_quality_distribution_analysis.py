#!/usr/bin/env python3
"""
Test Suite for Quality Distribution Analysis System (Task 5.6.2.3)

Comprehensive testing of distribution analysis, comparative analysis,
and reporting functionality with statistical validation.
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

from .quality_distribution_analyzer import QualityDistributionAnalyzer
from .quality_distribution_comparator import QualityDistributionComparator
from .quality_distribution_reporter import QualityDistributionReporter

# Add the monitoring directory to the path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


def _setup_distribution_test_db(db_path: str) -> None:
    """Create tables and populate distribution test data in db_path."""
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
        "priority_1": {"mean": 0.8, "std": 0.1},
        "priority_2": {"mean": 0.7, "std": 0.15},
        "priority_3": {"mean": 0.6, "std": 0.2},
    }
    tiers = list(tier_patterns.keys())
    conversations_data = []
    quality_data = []

    for i in range(300):
        tier = tiers[i % 3]
        dataset = f"test_dataset_{i % 2}"
        conversation_date = base_date + timedelta(days=i % 30)
        pattern = tier_patterns[tier]
        overall_quality = max(0.1, min(0.95, np.random.normal(pattern["mean"], pattern["std"])))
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


def _record_distribution_step(test_results: dict, label: str, fn) -> None:
    """Execute one distribution test step and record pass/fail details."""
    try:
        detail = fn()
        test_results["passed_tests"] += 1
        suffix = f" ({detail})" if detail else ""
        test_results["test_details"].append(f"✅ {label}: PASSED{suffix}")
    except Exception as e:
        test_results["failed_tests"] += 1
        test_results["test_details"].append(f"❌ {label}: FAILED - {e}")
    test_results["total_tests"] += 1


def _dist_step_analysis(analyzer: QualityDistributionAnalyzer, state: dict, test_results: dict) -> None:
    def test_data_loading() -> str:
        df = analyzer.load_quality_data(days_back=30)
        assert not df.empty, "DataFrame should not be empty"
        assert len(df) >= 290, f"Expected at least 290 records, got {len(df)}"
        assert len(df) <= 300, f"Expected at most 300 records, got {len(df)}"
        state["df"] = df
        return f"{len(df)} records"

    def test_distribution_analysis() -> None:
        analysis = analyzer.analyze_quality_distribution(state["df"]["overall_quality"], "overall_quality")
        assert analysis.sample_size >= 290, f"Expected at least 290 samples, got {analysis.sample_size}"
        assert analysis.statistics.mean > 0, "Mean should be positive"
        assert len(analysis.normality_tests) > 0, "Should have normality tests"
        state["distribution_analysis"] = analysis

    def test_statistical_calculations() -> None:
        stats = state["distribution_analysis"].statistics
        assert 0 <= stats.mean <= 1
        assert stats.std_dev > 0
        assert stats.min_value <= stats.max_value
        assert stats.q1 <= stats.median <= stats.q3

    def test_normality_tests() -> None:
        normality_tests = state["distribution_analysis"].normality_tests
        assert len(normality_tests) > 0
        assert all(hasattr(test, "test_name") for test in normality_tests)
        assert all(hasattr(test, "p_value") for test in normality_tests)

    def test_outlier_detection() -> None:
        assert isinstance(state["distribution_analysis"].outliers, list)

    for label, fn in [
        ("Data Loading", test_data_loading),
        ("Distribution Analysis", test_distribution_analysis),
        ("Statistical Calculations", test_statistical_calculations),
        ("Normality Tests", test_normality_tests),
        ("Outlier Detection", test_outlier_detection),
    ]:
        _record_distribution_step(test_results, label, fn)


def _dist_step_comparative_and_reporting(
    analyzer: QualityDistributionAnalyzer,
    comparator: QualityDistributionComparator,
    state: dict,
    test_results: dict,
) -> None:
    def test_tier_comparison() -> None:
        tier_comparison = comparator.compare_across_tiers(state["df"], "overall_quality")
        assert len(tier_comparison.groups) == 3
        assert len(tier_comparison.statistical_tests) > 0
        state["tier_comparison"] = tier_comparison

    def test_component_comparison() -> None:
        component_comparison = comparator.compare_across_components(state["df"])
        assert len(component_comparison.groups) >= 7
        state["component_comparison"] = component_comparison

    def test_correlation_analysis() -> None:
        correlation_analysis = comparator.calculate_correlation_analysis(state["df"])
        assert "correlation_matrix" in correlation_analysis
        assert "strongest_correlations" in correlation_analysis
        state["correlation_analysis"] = correlation_analysis

    def test_report_generation() -> None:
        temp_dir = tempfile.mkdtemp()
        reporter = QualityDistributionReporter(output_dir=temp_dir)
        reporter.analyzer = analyzer
        state["reporter"] = reporter

        report = reporter.generate_comprehensive_report(days_back=30)
        assert report.overall_distribution.sample_size >= 290
        assert len(report.executive_summary) > 0
        state["report"] = report

        json_path = reporter.save_report(report, format="json")
        assert Path(json_path).exists()
        shutil.rmtree(temp_dir)

    def test_visualizations() -> None:
        visualizations = state["reporter"].create_distribution_visualizations(state["report"])
        assert isinstance(visualizations, dict)
        assert len(visualizations) > 0

    for label, fn in [
        ("Tier Comparison", test_tier_comparison),
        ("Component Comparison", test_component_comparison),
        ("Correlation Analysis", test_correlation_analysis),
        ("Report Generation", test_report_generation),
        ("Visualization Creation", test_visualizations),
    ]:
        _record_distribution_step(test_results, label, fn)


def _run_distribution_suite(
    analyzer: QualityDistributionAnalyzer,
    comparator: QualityDistributionComparator,
) -> tuple[dict, dict]:
    """Run all distribution analysis checks and return test results and state."""
    test_results = {"total_tests": 0, "passed_tests": 0, "failed_tests": 0, "test_details": []}
    state: dict = {}
    _dist_step_analysis(analyzer, state, test_results)
    _dist_step_comparative_and_reporting(analyzer, comparator, state, test_results)
    return test_results, state


def run_comprehensive_test():
    """Run comprehensive test suite and generate report."""
    db_fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(db_fd)

    try:
        _setup_distribution_test_db(db_path)
        analyzer = QualityDistributionAnalyzer(db_path=db_path)
        comparator = QualityDistributionComparator(analyzer)
        test_results, state = _run_distribution_suite(analyzer, comparator)

        success_rate = (test_results["passed_tests"] / test_results["total_tests"]) * 100
        dist = state["distribution_analysis"]
        tier_cmp = state["tier_comparison"]
        comp_cmp = state["component_comparison"]
        corr = state["correlation_analysis"]

        report_data = {
            "test_suite": "Quality Distribution Analysis System",
            "task": "5.6.2.3",
            "timestamp": datetime.now(UTC).isoformat(),
            "results": test_results,
            "success_rate": success_rate,
            "status": "PASSED" if success_rate >= 80 else "FAILED",
            "distribution_analysis_sample": {
                "sample_size": dist.sample_size,
                "distribution_type": dist.distribution_type,
                "mean": dist.statistics.mean,
                "median": dist.statistics.median,
                "std_dev": dist.statistics.std_dev,
                "skewness": dist.statistics.skewness,
                "kurtosis": dist.statistics.kurtosis,
                "outliers_count": len(dist.outliers),
                "normality_tests_count": len(dist.normality_tests),
            },
            "comparative_analysis_sample": {
                "tier_groups": len(tier_cmp.groups),
                "tier_statistical_tests": len(tier_cmp.statistical_tests),
                "component_groups": len(comp_cmp.groups),
                "correlation_components": corr.get("component_count", 0),
            },
        }

        report_path = Path(__file__).parent / "quality_distribution_analysis_test_report.json"
        with open(report_path, "w") as f:
            json.dump(report_data, f, indent=2)

        return report_data
    finally:
        if os.path.exists(db_path):
            os.unlink(db_path)


if __name__ == "__main__":
    run_comprehensive_test()
