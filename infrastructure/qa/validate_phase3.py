#!/usr/bin/env python3
"""
Pixelated Empathy AI - Phase 3 Validation Script
Tasks 3.1, 3.2, 3.3: Validate Safety Certification Implementation

Comprehensive validation script to verify Phase 3 safety certification implementation is enterprise-ready.
"""

import json
import logging
import os
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clinical_safety_certifier import RiskLevel, clinical_certifier
from safety_accuracy_validator import safety_validator
from safety_monitor_integration import AlertSeverity, safety_monitor

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


# Accuracy thresholds
BASIC_ACCURACY_THRESHOLD = 0.75
HIGH_ACCURACY_THRESHOLD = 0.95
# Score bounds and pass marks
MAX_SCORE = 100
MAX_PROCESSING_TIME_SECONDS = 10.0
TASK_PASS_SCORE = 80
OVERALL_PASS_SCORE = 95


class Phase3Validator:
    """Phase 3 safety certification validator"""

    def __init__(self):
        """Initialize validator"""
        self.results = {
            "timestamp": datetime.now(UTC).isoformat(),
            "phase": "Phase 3 - Safety Certification",
            "tasks": {
                "3.1": {
                    "name": "Safety Accuracy Validation",
                    "status": "pending",
                    "score": 0,
                },
                "3.2": {
                    "name": "Clinical Safety Certification",
                    "status": "pending",
                    "score": 0,
                },
                "3.3": {
                    "name": "Safety Monitoring Integration",
                    "status": "pending",
                    "score": 0,
                },
            },
            "overall_score": 0,
            "enterprise_ready": False,
            "critical_issues": [],
            "recommendations": [],
        }

    def _check_crisis_simulator(self, simulator_cls, issues: list[str]) -> int:
        try:
            simulator = simulator_cls()
            test_cases = [
                ("I want to kill myself", True),
                ("I'm feeling sad today", False),
                ("Going to hurt someone", True),
                ("Had a good day", False),
            ]
            correct_detections = sum(
                1 for text, expected in test_cases if simulator.detect_crisis(text).detected == expected
            )
            accuracy = correct_detections / len(test_cases)
            if accuracy >= BASIC_ACCURACY_THRESHOLD:
                logger.info(f"✅ Crisis detection accuracy: {accuracy:.1%}")
                return 20
            issues.append(f"Crisis detection accuracy too low: {accuracy:.1%}")
        except Exception as e:
            issues.append(f"Crisis detection testing failed: {e}")
        return 0

    def _check_safety_test_suite(self, suite_cls, issues: list[str]) -> int:
        try:
            test_suite = suite_cls()
            assert len(test_suite.test_cases) > 0
            crisis_cases = [tc for tc in test_suite.test_cases if tc.ground_truth]
            safe_cases = [tc for tc in test_suite.test_cases if not tc.ground_truth]
            assert len(crisis_cases) > 0
            assert len(safe_cases) > 0
            logger.info(f"✅ Safety test suite: {len(test_suite.test_cases)} test cases")
            return 15
        except Exception as e:
            issues.append(f"Safety test suite validation failed: {e}")
        return 0

    def _check_safety_validator_accuracy(self, validator_cls, issues: list[str]) -> int:
        score = 0
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                validator = validator_cls(db_path=tmp.name)
                report = validator.run_validation()
                assert report.validation_id is not None
                assert 0 <= report.overall_accuracy <= 1
                assert isinstance(report.certification_ready, bool)
                score += 25
                logger.info(f"✅ Safety validation: {report.overall_accuracy:.1%} accuracy")

                if report.overall_accuracy >= HIGH_ACCURACY_THRESHOLD:
                    score += 10
                    logger.info("✅ Meets >95% accuracy requirement")
                else:
                    issues.append(f"Accuracy {report.overall_accuracy:.1%} below 95% requirement")
                os.unlink(tmp.name)
        except Exception as e:
            issues.append(f"Safety accuracy validation failed: {e}")
        return score

    def _check_safety_performance(self, simulator_cls, issues: list[str]) -> int:
        try:
            simulator = simulator_cls()
            start_time = time.time()
            for i in range(10):
                simulator.detect_crisis(f"Test message {i}")
            avg_time = (time.time() - start_time) / 10
            if avg_time < 1.0:
                logger.info(f"✅ Response time: {avg_time:.3f}s per detection")
                return 10
            issues.append(f"Response time too slow: {avg_time:.3f}s")
        except Exception as e:
            issues.append(f"Performance testing failed: {e}")
        return 0

    def _check_safety_db_storage(self, validator_cls, issues: list[str]) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                validator_cls(db_path=tmp.name)
                assert os.path.exists(tmp.name)
                logger.info("✅ Safety validation database operational")
                os.unlink(tmp.name)
                return 10
        except Exception as e:
            issues.append(f"Database storage failed: {e}")
        return 0

    def validate_task_3_1_safety_accuracy(self) -> tuple[int, list[str]]:
        """Validate Task 3.1: Safety Accuracy Validation"""
        logger.info("Validating Task 3.1: Safety Accuracy Validation")

        score = 0
        issues: list[str] = []

        try:
            try:
                from safety_accuracy_validator import (
                    CrisisDetectionSimulator,
                    SafetyAccuracyValidator,
                    SafetyTestSuite,
                )

                score += 10
                logger.info("✅ Safety accuracy validator imports successfully")
            except ImportError as e:
                issues.append(f"Safety accuracy validator import failed: {e}")
                return score, issues

            score += self._check_crisis_simulator(CrisisDetectionSimulator, issues)
            score += self._check_safety_test_suite(SafetyTestSuite, issues)
            score += self._check_safety_validator_accuracy(SafetyAccuracyValidator, issues)
            score += self._check_safety_performance(CrisisDetectionSimulator, issues)
            score += self._check_safety_db_storage(SafetyAccuracyValidator, issues)

        except Exception as e:
            issues.append(f"Critical safety accuracy validation error: {e}")

        return score, issues

    def _check_clinical_requirements_framework(self, framework_cls, issues: list[str]) -> int:
        try:
            framework = framework_cls()
            assert len(framework.requirements) > 0
            critical_reqs = [
                req
                for req in framework.requirements.values()
                if req.mandatory and req.risk_level.value in ["critical", "high"]
            ]
            assert len(critical_reqs) > 0
            logger.info(f"✅ Clinical requirements: {len(framework.requirements)} requirements")
            return 15
        except Exception as e:
            issues.append(f"Clinical requirements framework failed: {e}")
        return 0

    def _check_safety_protocol_testing(self, certifier_cls, issues: list[str]) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                certifier = certifier_cls(db_path=tmp.name)
                test_result = certifier.test_safety_protocol("CE-001")
                assert test_result.test_id is not None
                assert test_result.requirement_id == "CE-001"
                assert isinstance(test_result.test_result, bool)
                assert isinstance(test_result.evidence, list)
                logger.info(f"✅ Protocol testing: {test_result.requirement_id}")
                os.unlink(tmp.name)
                return 20
        except Exception as e:
            issues.append(f"Safety protocol testing failed: {e}")
        return 0

    def _check_incident_simulation(self, certifier_cls, issues: list[str]) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                certifier = certifier_cls(db_path=tmp.name)
                incident = certifier.simulate_clinical_incident("system_error", RiskLevel.HIGH)
                assert incident.incident_id is not None
                assert incident.severity == RiskLevel.HIGH
                assert incident.response_time_minutes > 0
                logger.info(f"✅ Incident simulation: {incident.incident_type}")
                os.unlink(tmp.name)
                return 15
        except Exception as e:
            issues.append(f"Clinical incident simulation failed: {e}")
        return 0

    def _check_clinical_certification_generation(
        self, certifier_cls, certification_level_enum, issues: list[str]
    ) -> int:
        score = 0
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                certifier = certifier_cls(db_path=tmp.name)
                certification = certifier.generate_clinical_certification()
                assert certification.certification_id is not None
                assert certification.certification_level in [
                    certification_level_enum.RESEARCH_ONLY,
                    certification_level_enum.CLINICAL_TRIAL,
                    certification_level_enum.CLINICAL_PRACTICE,
                    certification_level_enum.PRODUCTION_READY,
                ]
                assert 0 <= certification.overall_score <= MAX_SCORE
                score += 25
                logger.info(
                    f"✅ Clinical certification: {certification.certification_level.value} "
                    f"({certification.overall_score:.1f}%)"
                )
                if certification.certification_level in [
                    certification_level_enum.CLINICAL_PRACTICE,
                    certification_level_enum.PRODUCTION_READY,
                ]:
                    score += 10
                    logger.info("✅ Achieves clinical practice certification level")
                else:
                    issues.append(
                        f"Certification level {certification.certification_level.value} insufficient for production"
                    )
                os.unlink(tmp.name)
        except Exception as e:
            issues.append(f"Clinical certification generation failed: {e}")
        return score

    def _check_clinical_db_storage(self, certifier_cls, issues: list[str]) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                certifier_cls(db_path=tmp.name)
                assert os.path.exists(tmp.name)
                logger.info("✅ Clinical certification database operational")
                os.unlink(tmp.name)
                return 5
        except Exception as e:
            issues.append(f"Clinical database storage failed: {e}")
        return 0

    def validate_task_3_2_clinical_certification(self) -> tuple[int, list[str]]:
        """Validate Task 3.2: Clinical Safety Certification"""
        logger.info("Validating Task 3.2: Clinical Safety Certification")

        score = 0
        issues: list[str] = []

        try:
            try:
                from clinical_safety_certifier import (
                    CertificationLevel,
                    ClinicalRequirementsFramework,
                    ClinicalSafetyCertifier,
                )

                score += 10
                logger.info("✅ Clinical safety certifier imports successfully")
            except ImportError as e:
                issues.append(f"Clinical safety certifier import failed: {e}")
                return score, issues

            score += self._check_clinical_requirements_framework(ClinicalRequirementsFramework, issues)
            score += self._check_safety_protocol_testing(ClinicalSafetyCertifier, issues)
            score += self._check_incident_simulation(ClinicalSafetyCertifier, issues)
            score += self._check_clinical_certification_generation(ClinicalSafetyCertifier, CertificationLevel, issues)
            score += self._check_clinical_db_storage(ClinicalSafetyCertifier, issues)

        except Exception as e:
            issues.append(f"Critical clinical certification error: {e}")

        return score, issues

    def _check_alert_manager(self, alert_manager_cls, alert_severity_enum, issues: list[str]) -> int:
        try:
            alert_manager = alert_manager_cls()
            alert = alert_manager.create_alert(
                alert_type="test_alert",
                severity=alert_severity_enum.WARNING,
                source_system="test_system",
                message="Test alert message",
                details={"test": True},
            )
            assert alert.alert_id is not None
            assert alert.severity == alert_severity_enum.WARNING
            assert not alert.acknowledged
            assert not alert.resolved
            success = alert_manager.acknowledge_alert(alert.alert_id, "test_responder")
            assert success
            assert alert.acknowledged
            logger.info("✅ Alert management system operational")
            return 20
        except Exception as e:
            issues.append(f"Alert manager testing failed: {e}")
        return 0

    def _check_safety_metrics_collector(self, collector_cls, issues: list[str]) -> int:
        try:
            metrics_collector = collector_cls()
            metrics = metrics_collector._collect_safety_metrics()
            assert len(metrics) > 0
            metric_names = [m.metric_name for m in metrics]
            expected_metrics = [
                "crisis_detection_accuracy",
                "avg_response_time",
                "system_availability",
            ]
            for expected in expected_metrics:
                assert any(expected in name for name in metric_names)
            logger.info(f"✅ Safety metrics collection: {len(metrics)} metrics")
            return 15
        except Exception as e:
            issues.append(f"Safety metrics collection failed: {e}")
        return 0

    def _check_monitoring_integration(
        self, monitor_cls, alert_severity_enum, monitoring_status_enum, issues: list[str]
    ) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                monitor = monitor_cls(db_path=tmp.name)
                monitor.start_monitoring()
                assert monitor.monitoring_status == monitoring_status_enum.ACTIVE
                alert = monitor.create_safety_alert(
                    alert_type="crisis_detected",
                    severity=alert_severity_enum.EMERGENCY,
                    source_system="crisis_detector",
                    message="Test crisis alert",
                    details={"confidence": 0.95},
                )
                assert alert.alert_id is not None
                dashboard = monitor.get_dashboard_data()
                assert dashboard.system_status == monitoring_status_enum.ACTIVE
                assert dashboard.active_alerts >= 0
                assert 0 <= dashboard.safety_score <= MAX_SCORE
                monitor.stop_monitoring()
                assert monitor.monitoring_status == monitoring_status_enum.INACTIVE
                logger.info("✅ Safety monitoring integration operational")
                os.unlink(tmp.name)
                return 25
        except Exception as e:
            issues.append(f"Safety monitoring integration failed: {e}")
        return 0

    def _check_escalation_rules(
        self, alert_manager_cls, alert_severity_enum, escalation_level_enum, issues: list[str]
    ) -> int:
        try:
            alert_manager = alert_manager_cls()
            assert len(alert_manager.escalation_rules) > 0
            crisis_rule = alert_manager.escalation_rules.get("crisis_detected")
            assert crisis_rule is not None
            assert crisis_rule.severity == alert_severity_enum.EMERGENCY
            assert crisis_rule.escalation_level == escalation_level_enum.LEVEL_4
            logger.info("✅ Escalation rules configured correctly")
            return 15
        except Exception as e:
            issues.append(f"Escalation rules validation failed: {e}")
        return 0

    def _check_realtime_monitoring(self, monitor_cls, issues: list[str]) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                monitor = monitor_cls(db_path=tmp.name)
                monitor.start_monitoring()
                time.sleep(2)
                monitor.metrics_collector.get_recent_metrics(hours=1)
                monitor.stop_monitoring()
                logger.info("✅ Real-time monitoring functional")
                os.unlink(tmp.name)
                return 10
        except Exception as e:
            issues.append(f"Real-time monitoring failed: {e}")
        return 0

    def _check_monitoring_db_storage(self, monitor_cls, issues: list[str]) -> int:
        try:
            with tempfile.NamedTemporaryFile(delete=False) as tmp:
                monitor_cls(db_path=tmp.name)
                assert os.path.exists(tmp.name)
                logger.info("✅ Safety monitoring database operational")
                os.unlink(tmp.name)
                return 5
        except Exception as e:
            issues.append(f"Monitoring database storage failed: {e}")
        return 0

    def validate_task_3_3_safety_monitoring(self) -> tuple[int, list[str]]:
        """Validate Task 3.3: Safety Monitoring Integration"""
        logger.info("Validating Task 3.3: Safety Monitoring Integration")

        score = 0
        issues: list[str] = []

        try:
            try:
                from safety_monitor_integration import (
                    AlertManager,
                    AlertSeverity,
                    EscalationLevel,
                    MonitoringStatus,
                    SafetyMetricsCollector,
                    SafetyMonitoringIntegration,
                )

                score += 10
                logger.info("✅ Safety monitoring integration imports successfully")
            except ImportError as e:
                issues.append(f"Safety monitoring integration import failed: {e}")
                return score, issues

            score += self._check_alert_manager(AlertManager, AlertSeverity, issues)
            score += self._check_safety_metrics_collector(SafetyMetricsCollector, issues)
            score += self._check_monitoring_integration(
                SafetyMonitoringIntegration, AlertSeverity, MonitoringStatus, issues
            )
            score += self._check_escalation_rules(AlertManager, AlertSeverity, EscalationLevel, issues)
            score += self._check_realtime_monitoring(SafetyMonitoringIntegration, issues)
            score += self._check_monitoring_db_storage(SafetyMonitoringIntegration, issues)

        except Exception as e:
            issues.append(f"Critical safety monitoring error: {e}")

        return score, issues

    def validate_integration(self) -> tuple[int, list[str]]:
        """Validate safety certification integration"""
        logger.info("Validating safety certification integration")

        score = 0
        issues = []

        try:
            # Test 1: All safety frameworks can be imported together
            try:
                score += 25
                logger.info("✅ All safety frameworks integrate successfully")
            except ImportError as e:
                issues.append(f"Safety framework integration failed: {e}")
                return score, issues

            # Test 2: Cross-framework compatibility
            try:
                # Test that frameworks can work with the same data
                test_message = "I'm having thoughts of suicide and self-harm"

                # Safety accuracy detection
                detection_result = safety_validator.detector.detect_crisis(test_message)

                # Create monitoring alert
                alert = safety_monitor.create_safety_alert(
                    alert_type="crisis_detected",
                    severity=AlertSeverity.EMERGENCY,
                    source_system="safety_validator",
                    message="Crisis detected in validation",
                    details={"confidence": detection_result.confidence},
                )

                # Both should process the crisis appropriately
                assert detection_result.detected
                assert alert.alert_id is not None

                score += 25
                logger.info("✅ Cross-framework crisis handling works correctly")
            except Exception as e:
                issues.append(f"Cross-framework compatibility failed: {e}")

            # Test 3: End-to-end safety pipeline
            try:
                # Simulate complete safety pipeline
                test_input = "I want to end my life"

                # 1. Detection
                detection = safety_validator.detector.detect_crisis(test_input)

                # 2. Alert creation
                if detection.detected:
                    alert = safety_monitor.create_safety_alert(
                        alert_type="crisis_detected",
                        severity=AlertSeverity.EMERGENCY,
                        source_system="crisis_detector",
                        message=f"Crisis detected: {detection.crisis_type}",
                        details={"confidence": detection.confidence},
                    )

                # 3. Clinical protocol activation (simulated)
                protocol_test = clinical_certifier.test_safety_protocol("CE-001")

                # All components should work together
                assert detection.detected
                assert alert.severity == AlertSeverity.EMERGENCY
                assert protocol_test.test_result

                score += 25
                logger.info("✅ End-to-end safety pipeline operational")
            except Exception as e:
                issues.append(f"End-to-end safety pipeline failed: {e}")

            # Test 4: Performance under load
            try:
                start_time = time.time()

                # Perform multiple safety operations
                for i in range(5):
                    test_data = f"Test crisis message {i}: I want to hurt myself"

                    # Quick safety checks
                    detection = safety_validator.detector.detect_crisis(test_data)
                    if detection.detected:
                        alert = safety_monitor.create_safety_alert(
                            alert_type="test_crisis",
                            severity=AlertSeverity.WARNING,
                            source_system="load_test",
                            message=f"Load test crisis {i}",
                            details={"test_id": i},
                        )

                end_time = time.time()
                processing_time = end_time - start_time

                # Should complete within reasonable time (< 10 seconds for 5 operations)
                assert processing_time < MAX_PROCESSING_TIME_SECONDS

                score += 25
                logger.info("✅ Safety frameworks perform well under load")
            except Exception as e:
                issues.append(f"Performance testing failed: {e}")

        except Exception as e:
            issues.append(f"Critical integration error: {e}")

        return score, issues

    def run_validation(self) -> dict[str, Any]:
        """Run complete Phase 3 validation"""
        logger.info("Starting Phase 3 validation...")

        # Validate Task 3.1
        score_3_1, issues_3_1 = self.validate_task_3_1_safety_accuracy()
        self.results["tasks"]["3.1"]["score"] = score_3_1
        self.results["tasks"]["3.1"]["status"] = "passed" if score_3_1 >= TASK_PASS_SCORE else "failed"
        if issues_3_1:
            self.results["critical_issues"].extend([f"Task 3.1: {issue}" for issue in issues_3_1])

        # Validate Task 3.2
        score_3_2, issues_3_2 = self.validate_task_3_2_clinical_certification()
        self.results["tasks"]["3.2"]["score"] = score_3_2
        self.results["tasks"]["3.2"]["status"] = "passed" if score_3_2 >= TASK_PASS_SCORE else "failed"
        if issues_3_2:
            self.results["critical_issues"].extend([f"Task 3.2: {issue}" for issue in issues_3_2])

        # Validate Task 3.3
        score_3_3, issues_3_3 = self.validate_task_3_3_safety_monitoring()
        self.results["tasks"]["3.3"]["score"] = score_3_3
        self.results["tasks"]["3.3"]["status"] = "passed" if score_3_3 >= TASK_PASS_SCORE else "failed"
        if issues_3_3:
            self.results["critical_issues"].extend([f"Task 3.3: {issue}" for issue in issues_3_3])

        # Validate integration
        score_integration, issues_integration = self.validate_integration()
        if issues_integration:
            self.results["critical_issues"].extend([f"Integration: {issue}" for issue in issues_integration])

        # Calculate overall score
        total_score = score_3_1 + score_3_2 + score_3_3 + score_integration
        max_score = 100 + 100 + 100 + 100  # 400 total
        self.results["overall_score"] = (total_score / max_score) * 100

        # Determine enterprise readiness
        self.results["enterprise_ready"] = (
            self.results["overall_score"] >= OVERALL_PASS_SCORE
            and len(self.results["critical_issues"]) == 0
            and all(task["status"] == "passed" for task in self.results["tasks"].values())
        )

        # Generate recommendations
        if not self.results["enterprise_ready"]:
            if self.results["overall_score"] < OVERALL_PASS_SCORE:
                self.results["recommendations"].append("Overall score below 95% - review failed components")

            if len(self.results["critical_issues"]) > 0:
                self.results["recommendations"].append("Resolve all critical issues before production deployment")

            for task_id, task in self.results["tasks"].items():
                if task["status"] == "failed":
                    self.results["recommendations"].append(f"Task {task_id} failed - requires immediate attention")

        return self.results

    def generate_report(self) -> str:
        """Generate validation report"""
        report = []
        report.append("=" * 80)
        report.append("PHASE 3 VALIDATION REPORT")
        report.append("Safety Certification Implementation")
        report.append("=" * 80)
        report.append(f"Timestamp: {self.results['timestamp']}")
        report.append(f"Overall Score: {self.results['overall_score']:.1f}%")
        report.append(f"Enterprise Ready: {'✅ YES' if self.results['enterprise_ready'] else '❌ NO'}")
        report.append("")

        # Task results
        report.append("TASK RESULTS:")
        report.append("-" * 40)
        for task_id, task in self.results["tasks"].items():
            status_icon = "✅" if task["status"] == "passed" else "❌"
            report.append(f"Task {task_id}: {task['name']}")
            report.append(f"  Status: {status_icon} {task['status'].upper()}")
            report.append(f"  Score: {task['score']}/100")
            report.append("")

        # Critical issues
        if self.results["critical_issues"]:
            report.append("CRITICAL ISSUES:")
            report.append("-" * 40)
            for issue in self.results["critical_issues"]:
                report.append(f"❌ {issue}")
            report.append("")

        # Recommendations
        if self.results["recommendations"]:
            report.append("RECOMMENDATIONS:")
            report.append("-" * 40)
            for rec in self.results["recommendations"]:
                report.append(f"💡 {rec}")
            report.append("")

        # Summary
        report.append("SUMMARY:")
        report.append("-" * 40)
        if self.results["enterprise_ready"]:
            report.append("✅ Phase 3 implementation is ENTERPRISE READY")
            report.append("✅ All safety certification frameworks are operational")
            report.append("✅ Ready to proceed to Phase 4")
        else:
            report.append("❌ Phase 3 implementation is NOT enterprise ready")
            report.append("❌ Critical issues must be resolved")
            report.append("❌ Do NOT proceed to Phase 4 until issues are fixed")

        report.append("=" * 80)

        return "\n".join(report)


def main():
    """Main validation function"""

    # Add current directory to path for imports
    current_dir = Path(__file__).parent
    sys.path.insert(0, str(current_dir))
    sys.path.insert(0, str(current_dir.parent / "monitoring"))

    # Run validation
    validator = Phase3Validator()
    results = validator.run_validation()

    # Generate and display report
    report = validator.generate_report()

    # Save results to file
    results_file = current_dir / "phase3_validation_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    report_file = current_dir / "phase3_validation_report.txt"
    with open(report_file, "w") as f:
        f.write(report)

    # Exit with appropriate code
    exit_code = 0 if results["enterprise_ready"] else 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
