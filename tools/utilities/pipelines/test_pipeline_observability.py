"""Tests for pipeline observability module (PIX-507)."""

import threading
import time
import unittest
from datetime import datetime as real_datetime, tzinfo
from unittest.mock import patch

from ai.tools.utilities.pipelines import pipeline_observability
from ai.tools.utilities.pipelines.pipeline_observability import (
    FailureSeverity,
    HealthStatus,
    PipelineHealthSummary,
    PipelineMetricsCollector,
    StageExecutionRecord,
    get_health_summary,
    get_prometheus_metrics,
    record_failure,
    record_stage_execution,
)
from ai.tools.utilities.pipelines.training_readiness_gates import (
    TrainingReadinessGates,
)


class TestPipelineMetricsCollector(unittest.TestCase):
    """Test PipelineMetricsCollector functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.collector = PipelineMetricsCollector(max_history=100)

    def test_record_stage_execution_records_metric(self):
        """Test that stage execution is recorded correctly."""
        self.collector.record_stage_execution(
            StageExecutionRecord(
                stage_name="normalize",
                duration_ms=45.5,
                input_size=100,
                output_size=95,
                status="completed",
            )
        )

        throughput = self.collector.get_throughput_metrics()
        assert throughput.total_records_in == 100
        assert throughput.total_records_out == 95
        assert "normalize" in throughput.stage_metrics
        assert throughput.stage_metrics["normalize"]["count"] == 1
        assert round(abs(throughput.stage_metrics["normalize"]["avg_ms"] - 45.5), 1) == 0

    def test_record_stage_execution_tracks_failures(self):
        """Test that stage failures are tracked."""
        self.collector.record_stage_execution(
            StageExecutionRecord(
                stage_name="validate",
                duration_ms=10.0,
                input_size=50,
                output_size=0,
                status="failed",
                error="Validation failed: missing required field",
            )
        )

        throughput = self.collector.get_throughput_metrics()
        assert throughput.stage_metrics["validate"]["failures"] == 1

    def test_multiple_stage_executions_aggregate_correctly(self):
        """Test that multiple executions are properly aggregated."""
        for i in range(5):
            self.collector.record_stage_execution(
                StageExecutionRecord(
                    stage_name="normalize",
                    duration_ms=40.0 + i * 5,
                    input_size=100,
                    output_size=90 + i,
                    status="completed",
                )
            )

        throughput = self.collector.get_throughput_metrics()
        assert throughput.stage_metrics["normalize"]["count"] == 5
        assert round(abs(throughput.stage_metrics["normalize"]["avg_ms"] - 50.0), 0) == 0

    def test_throughput_metrics_with_time_window(self):
        """Test that time window filtering includes recent metrics.

        Uses a generous 300-second window so CI scheduling jitter (milliseconds)
        cannot cause the just-recorded metric to fall outside the window.
        The module has no clock-injection seam, so we cannot deterministically
        test *exclusion* of old metrics; instead we verify the filtering code
        path runs correctly and includes freshly-recorded metrics.
        """
        self.collector.record_stage_execution(
            StageExecutionRecord(
                stage_name="normalize",
                duration_ms=50.0,
                input_size=100,
                output_size=90,
                status="completed",
            )
        )

        # Generous window: 5 minutes >> any conceivable CI scheduling delay
        throughput = self.collector.get_throughput_metrics(window_seconds=300)

        assert throughput.total_records_in == 100
        assert throughput.total_records_out == 90
        assert "normalize" in throughput.stage_metrics
        assert throughput.stage_metrics["normalize"]["count"] == 1
        assert round(abs(throughput.stage_metrics["normalize"]["avg_ms"] - 50.0), 1) == 0

        throughput_no_window = self.collector.get_throughput_metrics()
        assert throughput_no_window.total_records_in == 100
        assert throughput_no_window.stage_metrics["normalize"]["count"] == 1

    def test_get_health_summary_returns_valid_structure(self):
        """Test that health summary has all required fields."""
        health = self.collector.get_health_summary()

        assert isinstance(health, PipelineHealthSummary)
        assert "status" in health.to_dict()
        assert "throughput" in health.to_dict()
        assert "readiness" in health.to_dict()
        assert "failures" in health.to_dict()
        assert "last_updated" in health.to_dict()

    def test_health_status_is_healthy_when_no_failures(self):
        """Test that health status is HEALTHY with no failures."""
        self.collector.record_stage_execution(
            StageExecutionRecord(
                stage_name="normalize",
                duration_ms=50.0,
                input_size=100,
                output_size=100,
                status="completed",
            )
        )

        health = self.collector.get_health_summary()
        assert health.status == HealthStatus.HEALTHY.value

    def test_health_status_is_degraded_with_failures(self):
        """Test that health status is DEGRADED with failures."""
        for _i in range(3):
            self.collector.record_stage_execution(
                StageExecutionRecord(
                    stage_name="validate",
                    duration_ms=10.0,
                    input_size=100,
                    output_size=0,
                    status="failed",
                    error="Validation error",
                )
            )

        health = self.collector.get_health_summary()
        assert health.status == HealthStatus.DEGRADED.value

    def test_health_status_is_unhealthy_with_many_failures(self):
        """Test that health status is UNHEALTHY with many failures."""
        for _i in range(25):
            self.collector.record_stage_execution(
                StageExecutionRecord(
                    stage_name="validate",
                    duration_ms=10.0,
                    input_size=100,
                    output_size=0,
                    status="failed",
                    error="Validation error",
                )
            )

        health = self.collector.get_health_summary()
        assert health.status == HealthStatus.UNHEALTHY.value

    def test_prometheus_metrics_format(self):
        """Test that Prometheus metrics are in correct format."""
        self.collector.record_stage_execution(
            StageExecutionRecord(
                stage_name="normalize",
                duration_ms=50.0,
                input_size=100,
                output_size=95,
                status="completed",
            )
        )

        metrics_output = get_prometheus_metrics()

        assert "pipeline_health_status" in metrics_output
        assert "pipeline_stage_duration_ms" in metrics_output
        assert "pipeline_stage_records_total" in metrics_output
        assert "pipeline_health_last_updated" in metrics_output

    def test_global_collector_singleton(self):
        """Test that global collector is singleton."""
        from ai.tools.utilities.pipelines.pipeline_observability import get_metrics_collector

        collector1 = get_metrics_collector()
        collector2 = get_metrics_collector()

        assert collector1 is collector2

    def test_convenience_functions_work(self):
        """Test convenience record functions."""
        record_stage_execution(
            StageExecutionRecord(
                stage_name="normalize",
                duration_ms=50.0,
                input_size=100,
                output_size=95,
                status="completed",
            )
        )

        record_failure(
            stage="validate",
            error_message="Test error",
            severity=FailureSeverity.MEDIUM,
        )

        health = get_health_summary()
        assert health.failures.total_failures is not None


class TestFailureTracker(unittest.TestCase):
    """Test failure tracking and regression detection."""

    def setUp(self):
        """Set up test fixtures."""
        self.collector = PipelineMetricsCollector(max_history=100)

    def test_failure_records_are_tracked(self):
        """Test that failures are properly recorded."""
        self.collector.record_failure(
            stage="validate",
            gate="quality_floors",
            package_id="pkg-001",
            error_message="Quality floor not met: empathy 0.65 < floor 0.70",
            severity=FailureSeverity.HIGH,
        )

        failures = self.collector.get_failure_metrics()
        assert failures.total_failures == 1
        assert failures.by_stage["validate"] == 1
        assert failures.by_gate["quality_floors"] == 1

    def test_regression_detected_when_same_failure_repeats(self):
        """Test that regressions are detected when same pattern repeats."""
        error_msg = "Quality floor not met: empathy"

        # Record same failure pattern multiple times
        for i in range(3):
            self.collector.record_failure(
                stage="validate",
                gate="quality_floors",
                package_id=f"pkg-{i:03d}",
                error_message=error_msg,
                severity=FailureSeverity.HIGH,
            )

        failures = self.collector.get_failure_metrics()
        assert failures.regressions_detected == 1
        assert len(failures.alert_regressions) == 1
        assert failures.alert_regressions[0].occurrences == 3

    def test_no_regression_when_failure_is_unique(self):
        """Test that unique failures don't trigger regression alerts."""
        self.collector.record_failure(
            stage="validate",
            gate="completeness",
            package_id="pkg-001",
            error_message="Missing required field: source",
            severity=FailureSeverity.MEDIUM,
        )

        self.collector.record_failure(
            stage="normalize",
            gate=None,
            package_id="pkg-002",
            error_message="Different error message",
            severity=FailureSeverity.LOW,
        )

        failures = self.collector.get_failure_metrics()
        assert failures.regressions_detected == 0


class TestReadinessIntegration(unittest.TestCase):
    """Test integration with TrainingReadinessGates."""

    def setUp(self):
        """Set up test fixtures."""
        self.collector = PipelineMetricsCollector(max_history=100)
        self.gates = TrainingReadinessGates()

    def test_readiness_result_recorded(self):
        """Test that readiness results are recorded correctly."""
        records = [
            {
                "id": "1",
                "text": "Hello, how are you feeling today?",
                "stage": "stage1_foundation",
                "source": "test",
                "created_at": "2024-01-01T00:00:00Z",
                "empathy_score": 0.8,
                "clinical_score": 0.5,
                "safety_score": 1.0,
            }
        ]

        result = self.gates.validate_package(
            package_id="pkg-test-001",
            stage_id="stage1_foundation",
            records=records,
            metrics={"empathy_score": 0.8, "clinical_score": 0.5, "safety_score": 1.0},
        )

        self.collector.record_readiness_result(result)

        readiness = self.collector.get_readiness_metrics()
        assert readiness.total_validations == 1
        assert readiness.passed == 1

    def test_failed_readiness_result_triggers_failure(self):
        """Test that failed readiness results are recorded as failures."""
        records = [
            {
                "id": "1",
                "text": "Hi",  # Too short
                "stage": "stage1_foundation",
                "source": "test",
                "created_at": "2024-01-01T00:00:00Z",
            }
        ]

        result = self.gates.validate_package(
            package_id="pkg-test-002",
            stage_id="stage1_foundation",
            records=records,
        )

        self.collector.record_readiness_result(result)

        readiness = self.collector.get_readiness_metrics()
        assert readiness.total_validations == 1
        assert readiness.failed == 1

        failures = self.collector.get_failure_metrics()
        assert failures.total_failures > 0


class TestHealthSummarySerialization(unittest.TestCase):
    """Test PipelineHealthSummary serialization."""

    def test_to_dict_returns_serializable_structure(self):
        """Test that health summary serializes to dict correctly."""
        collector = PipelineMetricsCollector(max_history=10)
        collector.record_stage_execution(
            StageExecutionRecord(
                stage_name="normalize",
                duration_ms=50.0,
                input_size=100,
                output_size=95,
                status="completed",
            )
        )

        health = collector.get_health_summary()
        health_dict = health.to_dict()

        assert isinstance(health_dict, dict)
        assert health_dict["status"] == "healthy"
        assert isinstance(health_dict["throughput"], dict)
        assert isinstance(health_dict["readiness"], dict)
        assert isinstance(health_dict["failures"], dict)
        assert "last_updated" in health_dict


class TestEdgeCases(unittest.TestCase):
    """Test edge cases and error handling."""

    def setUp(self):
        """Set up test fixtures."""
        self.collector = PipelineMetricsCollector(max_history=10)

    def test_empty_collector_returns_zeros(self):
        """Test that empty collector returns zero values."""
        throughput = self.collector.get_throughput_metrics()
        assert throughput.total_records_in == 0
        assert throughput.total_records_out == 0

        readiness = self.collector.get_readiness_metrics()
        assert readiness.total_validations == 0

        failures = self.collector.get_failure_metrics()
        assert failures.total_failures == 0

    def test_health_summary_with_no_data(self):
        """Test health summary structure with no data."""
        health = self.collector.get_health_summary()

        assert health.status == HealthStatus.HEALTHY.value
        assert health.throughput.total_records_in == 0

    def test_max_history_trimming(self):
        """Test that old metrics are trimmed when exceeding max_history."""
        # Create collector with small history
        collector = PipelineMetricsCollector(max_history=5)

        # Add more than max_history entries
        for _i in range(10):
            collector.record_stage_execution(
                StageExecutionRecord(
                    stage_name="normalize",
                    duration_ms=50.0,
                    input_size=100,
                    output_size=95,
                    status="completed",
                )
            )

        throughput = collector.get_throughput_metrics()
        # Should have only 5 entries (the most recent)
        assert throughput.stage_metrics["normalize"]["count"] == 5


class _GateBlockingDatetime:
    """``datetime`` stand-in that parks callers at failure-record construction.

    ``_record_failure`` derives its ``failure_id`` from the current record
    count and then timestamps the record. Parking every caller at the
    timestamp step guarantees concurrent callers have already computed their
    ids, so a missing lock shows up deterministically as duplicate
    ``failure_id`` values instead of a timing-dependent race.
    """

    def __init__(self, gate: threading.Event) -> None:
        self._gate = gate

    def now(self, tz: tzinfo | None = None) -> real_datetime:
        self._gate.wait(timeout=5)
        return real_datetime.now(tz)


CONCURRENT_RECORDERS = 2
REPEATED_PATTERN_RECORDS = 3


class TestFailureRecordingConcurrency(unittest.TestCase):
    """Thread-safety and counting semantics of failure recording.

    ``record_stage_execution`` and ``record_readiness_result`` call
    ``_record_failure`` while already holding the collector lock, so that lock
    must be reentrant (see #644). The public ``record_failure`` path calls it
    with no lock held, so ``_record_failure`` must take the lock itself or its
    append/trim sequence races.
    """

    def test_concurrent_failures_do_not_collide_on_failure_id(self):
        """Two concurrent recorders must not derive the same failure_id."""
        collector = PipelineMetricsCollector(max_history=100)
        gate = threading.Event()
        barrier = threading.Barrier(CONCURRENT_RECORDERS)
        errors: list[BaseException] = []

        def _record(index: int) -> None:
            try:
                barrier.wait(timeout=5)
                collector.record_failure(
                    stage="validate",
                    gate="quality_floors",
                    package_id=f"pkg-{index:03d}",
                    error_message=f"concurrent failure probe {index}",
                    severity=FailureSeverity.HIGH,
                )
            except BaseException as exc:  # surfaced on the main thread below
                errors.append(exc)

        threads = [
            threading.Thread(target=_record, args=(index,), name=f"failure-recorder-{index}", daemon=True)
            for index in range(CONCURRENT_RECORDERS)
        ]
        with patch.object(pipeline_observability, "datetime", _GateBlockingDatetime(gate)):
            for thread in threads:
                thread.start()
            # Give both recorders time to reach the record-construction step
            # (on a locked implementation the second one waits on the lock).
            time.sleep(0.2)
            gate.set()
            for thread in threads:
                thread.join(timeout=5)

        assert not any(thread.is_alive() for thread in threads), "record_failure deadlocked"
        assert errors == []

        failures = collector.get_failure_metrics()
        assert failures.total_failures == CONCURRENT_RECORDERS
        ids = sorted(record.failure_id for record in failures.recent_failures)
        assert ids == ["fail_1", "fail_2"], f"duplicate failure ids from a race: {ids}"

    def test_concurrent_failed_stage_execution_does_not_deadlock_or_lose_records(self):
        """Failed stages recorded from many threads must all be kept, without hanging."""
        collector = PipelineMetricsCollector(max_history=1000)
        thread_count = 8
        failures_per_thread = 25
        errors: list[BaseException] = []

        def _record_failed_stages(worker: int) -> None:
            try:
                for index in range(failures_per_thread):
                    collector.record_stage_execution(
                        StageExecutionRecord(
                            stage_name=f"stage-{worker}",
                            duration_ms=1.0,
                            input_size=1,
                            output_size=0,
                            status="failed",
                            error=f"stage failure {worker}-{index}",
                        )
                    )
            except BaseException as exc:  # surfaced on the main thread below
                errors.append(exc)

        threads = [
            threading.Thread(target=_record_failed_stages, args=(worker,), name=f"stage-worker-{worker}", daemon=True)
            for worker in range(thread_count)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert not any(thread.is_alive() for thread in threads), "record_stage_execution deadlocked"
        assert errors == []

        failures = collector.get_failure_metrics()
        expected = thread_count * failures_per_thread
        assert failures.total_failures == expected
        assert len({record.failure_id for record in collector._failure_records}) == expected

    def test_max_history_trim_holds_under_concurrency(self):
        """Concurrent failure recording must still respect the rolling window."""
        max_history = 25
        collector = PipelineMetricsCollector(max_history=max_history)
        errors: list[BaseException] = []

        def _record_many(worker: int) -> None:
            try:
                for index in range(50):
                    collector.record_failure(
                        stage=f"stage-{worker}",
                        error_message=f"trim probe {worker}-{index}",
                    )
            except BaseException as exc:
                errors.append(exc)

        threads = [
            threading.Thread(target=_record_many, args=(worker,), name=f"trim-worker-{worker}", daemon=True)
            for worker in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=10)

        assert not any(thread.is_alive() for thread in threads), "record_failure deadlocked"
        assert errors == []
        # The rolling window holds; failure_id is positional (len + 1) in both
        # copies, so ids repeat once the window saturates -- that pre-existing
        # behaviour is out of scope here, the record count is not.
        assert len(collector._failure_records) == max_history
        assert collector.get_failure_metrics().total_failures == max_history

    def test_repeated_patterns_are_not_deduplicated_at_record_time(self):
        """Every recorded failure is its own record; dedup happens only at read time.

        ``_detect_regressions`` groups identical ``stage:gate:error`` patterns
        when metrics are read. ``_record_failure`` itself must not claim to
        deduplicate: three identical failures produce three distinct records
        with ``count == 1`` each and a single regression alert counting three
        occurrences.
        """
        collector = PipelineMetricsCollector(max_history=100)
        for index in range(REPEATED_PATTERN_RECORDS):
            collector.record_failure(
                stage="validate",
                gate="quality_floors",
                package_id=f"pkg-{index:03d}",
                error_message="Quality floor not met: empathy",
                severity=FailureSeverity.HIGH,
            )

        failures = collector.get_failure_metrics()
        assert failures.total_failures == REPEATED_PATTERN_RECORDS
        assert [record.count for record in failures.recent_failures] == [1, 1, 1]
        assert len({record.failure_id for record in failures.recent_failures}) == REPEATED_PATTERN_RECORDS
        assert failures.regressions_detected == 1
        alert = failures.alert_regressions[0]
        assert alert.occurrences == REPEATED_PATTERN_RECORDS
        assert alert.failure_pattern == "validate:quality_floors:Quality floor not met: empathy"
        assert alert.affected_packages == ["pkg-000", "pkg-001", "pkg-002"]


if __name__ == "__main__":
    unittest.main(verbosity=2)
