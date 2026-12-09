#!/usr/bin/env python3
"""
Pixelated Empathy AI - Phase 2 Validation Script
Tasks 2.1, 2.2, 2.3: Validate Regulatory Compliance Implementation

Comprehensive validation script to verify Phase 2 regulatory compliance implementation is enterprise-ready.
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

from gdpr_validator import DataSubjectRequest, ProcessingPurpose, gdpr_validator
from hipaa_validator import hipaa_validator
from soc2_validator import soc2_validator

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
# Detection and score bounds
MIN_DETECTIONS = 2
MAX_SCORE = 100
MAX_PROCESSING_SECONDS = 5.0
TASK_PASS_SCORE = 80
OVERALL_PASS_SCORE = 95

logger = logging.getLogger(__name__)


class Phase2Validator:
    """Phase 2 regulatory compliance validator"""

    def __init__(self):
        """Initialize validator"""
        self.results = {
            "timestamp": datetime.now(UTC).isoformat(),
            "phase": "Phase 2 - Regulatory Compliance",
            "tasks": {
                "2.1": {
                    "name": "HIPAA Compliance Framework",
                    "status": "pending",
                    "score": 0,
                },
                "2.2": {
                    "name": "SOC2 Compliance Framework",
                    "status": "pending",
                    "score": 0,
                },
                "2.3": {
                    "name": "GDPR Compliance Framework",
                    "status": "pending",
                    "score": 0,
                },
            },
            "overall_score": 0,
            "enterprise_ready": False,
            "critical_issues": [],
            "recommendations": [],
        }

    def _run_check_group(
        self,
        checks: list[tuple[str, Any]],
        issues: list[str],
    ) -> int:
        """Run a sequence of (label, callable -> int) checks, accumulating score and errors."""
        score = 0
        for label, check in checks:
            try:
                score += check()
            except Exception as e:
                issues.append(f"{label} failed: {e}")
        return score

    def _hipaa_check_phi_detection(self, phi_detector_cls: Any, phi_type_cls: Any) -> int:
        detector = phi_detector_cls()
        detections = detector.detect_phi("Patient John Doe, SSN: 123-45-6789, Phone: (555) 123-4567")
        assert len(detections) >= MIN_DETECTIONS
        assert any(d.phi_type == phi_type_cls.SSN for d in detections)
        assert any(d.phi_type == phi_type_cls.PHONE for d in detections)
        logger.info("✅ PHI detection works correctly")
        return 20

    def _hipaa_check_encryption(self, encryption_cls: Any) -> int:
        encryption = encryption_cls()
        test_phi = "Patient medical record data"
        encrypted = encryption.encrypt_phi(test_phi)
        assert encrypted != test_phi
        assert encryption.decrypt_phi(encrypted) == test_phi
        logger.info("✅ HIPAA encryption works correctly")
        return 15

    def _hipaa_check_storage(self, storage_cls: Any, phi_type_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                storage = storage_cls(db_path=tmp.name)
                storage.log_phi_access(user_id="test_user", phi_type=phi_type_cls.NAME, action="access", success=True)
                logger.info("✅ HIPAA storage works correctly")
            finally:
                os.unlink(tmp.name)
        return 15

    def _hipaa_check_access(self, validator_cls: Any, storage_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                is_compliant, violations = validator.validate_data_access(
                    user_id="authorized_user",
                    data="Patient John Doe, DOB: 01/15/1980",
                    context="medical_record",
                )
                assert isinstance(is_compliant, bool)
                assert isinstance(violations, list)
                logger.info("✅ HIPAA data access validation works")
            finally:
                os.unlink(tmp.name)
        return 15

    def _hipaa_check_data_storage(self, validator_cls: Any, storage_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                is_compliant, violations = validator.validate_data_storage(
                    data="Patient medical record with SSN: 123-45-6789",
                    encrypted=False,
                )
                assert not is_compliant
                assert len(violations) > 0
                logger.info("✅ HIPAA storage validation works")
            finally:
                os.unlink(tmp.name)
        return 15

    def _hipaa_check_report(self, validator_cls: Any, storage_cls: Any, compliance_level_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                report = validator.generate_compliance_report()
                assert report.assessment_id is not None
                assert report.compliance_level in [
                    compliance_level_cls.COMPLIANT,
                    compliance_level_cls.NON_COMPLIANT,
                    compliance_level_cls.REQUIRES_REVIEW,
                ]
                assert 0 <= report.score <= MAX_SCORE
                logger.info("✅ HIPAA compliance reporting works")
            finally:
                os.unlink(tmp.name)
        return 10

    def validate_task_2_1_hipaa(self) -> tuple[int, list[str]]:
        """Validate Task 2.1: HIPAA Compliance Framework"""
        logger.info("Validating Task 2.1: HIPAA Compliance Framework")
        score = 0
        issues: list[str] = []

        try:
            try:
                from hipaa_validator import (
                    ComplianceLevel,
                    HIPAAEncryption,
                    HIPAAStorage,
                    HIPAAValidator,
                    PHIDetector,
                    PHIType,
                )

                score += 10
                logger.info("✅ HIPAA framework imports successfully")
            except ImportError as e:
                issues.append(f"HIPAA framework import failed: {e}")
                return score, issues

            score += self._run_check_group(
                [
                    ("PHI detection", lambda: self._hipaa_check_phi_detection(PHIDetector, PHIType)),
                    ("HIPAA encryption", lambda: self._hipaa_check_encryption(HIPAAEncryption)),
                    ("HIPAA storage", lambda: self._hipaa_check_storage(HIPAAStorage, PHIType)),
                    ("HIPAA data access validation", lambda: self._hipaa_check_access(HIPAAValidator, HIPAAStorage)),
                    ("HIPAA storage validation", lambda: self._hipaa_check_data_storage(HIPAAValidator, HIPAAStorage)),
                    (
                        "HIPAA compliance reporting",
                        lambda: self._hipaa_check_report(HIPAAValidator, HIPAAStorage, ComplianceLevel),
                    ),
                ],
                issues,
            )
        except Exception as e:
            issues.append(f"Critical HIPAA framework error: {e}")

        return score, issues

    def _soc2_check_monitoring(self, monitor_cls: Any) -> int:
        monitor = monitor_cls()
        metrics = monitor._collect_metrics()
        assert "cpu_usage" in metrics
        assert "memory_usage" in metrics
        assert "disk_usage" in metrics
        assert "timestamp" in metrics
        logger.info("✅ SOC2 system monitoring works correctly")
        return 20

    def _soc2_check_storage(self, storage_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                storage_cls(db_path=tmp.name)
                assert os.path.exists(tmp.name)
                logger.info("✅ SOC2 storage works correctly")
            finally:
                os.unlink(tmp.name)
        return 15

    def _soc2_check_control_testing(self, validator_cls: Any, storage_cls: Any, status_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                test_result = validator.test_control("CC6.1")
                assert test_result.control_id == "CC6.1"
                assert test_result.status in [
                    status_cls.COMPLIANT,
                    status_cls.NON_COMPLIANT,
                    status_cls.PARTIALLY_COMPLIANT,
                ]
                assert isinstance(test_result.evidence, list)
                logger.info("✅ SOC2 control testing works correctly")
                validator.monitor.stop_monitoring()
            finally:
                os.unlink(tmp.name)
        return 20

    def _soc2_check_availability(self, monitor_cls: Any) -> int:
        monitor = monitor_cls()
        monitor.metrics_history = [
            {"timestamp": datetime.now(UTC), "cpu_usage": 50.0, "memory_usage": 60.0, "uptime": 86400}
        ]
        availability_metrics = monitor.get_availability_metrics(hours=1)
        assert "availability" in availability_metrics
        assert "uptime" in availability_metrics
        assert "incidents" in availability_metrics
        logger.info("✅ SOC2 availability metrics work correctly")
        return 15

    def _soc2_check_assessment(self, validator_cls: Any, storage_cls: Any, status_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                assessment = validator.generate_soc2_assessment(period_days=1)
                assert assessment.assessment_id is not None
                assert assessment.overall_status in [
                    status_cls.COMPLIANT,
                    status_cls.NON_COMPLIANT,
                    status_cls.PARTIALLY_COMPLIANT,
                ]
                assert isinstance(assessment.principle_scores, dict)
                assert len(assessment.control_results) > 0
                logger.info("✅ SOC2 assessment generation works correctly")
                validator.monitor.stop_monitoring()
            finally:
                os.unlink(tmp.name)
        return 20

    def validate_task_2_2_soc2(self) -> tuple[int, list[str]]:
        """Validate Task 2.2: SOC2 Compliance Framework"""
        logger.info("Validating Task 2.2: SOC2 Compliance Framework")
        score = 0
        issues: list[str] = []

        try:
            try:
                from soc2_validator import (
                    ComplianceStatus,
                    SOC2Storage,
                    SOC2Validator,
                    SystemMonitor,
                )

                score += 10
                logger.info("✅ SOC2 framework imports successfully")
            except ImportError as e:
                issues.append(f"SOC2 framework import failed: {e}")
                return score, issues

            score += self._run_check_group(
                [
                    ("SOC2 system monitoring", lambda: self._soc2_check_monitoring(SystemMonitor)),
                    ("SOC2 storage", lambda: self._soc2_check_storage(SOC2Storage)),
                    (
                        "SOC2 control testing",
                        lambda: self._soc2_check_control_testing(SOC2Validator, SOC2Storage, ComplianceStatus),
                    ),
                    ("SOC2 availability metrics", lambda: self._soc2_check_availability(SystemMonitor)),
                    (
                        "SOC2 assessment generation",
                        lambda: self._soc2_check_assessment(SOC2Validator, SOC2Storage, ComplianceStatus),
                    ),
                ],
                issues,
            )
        except Exception as e:
            issues.append(f"Critical SOC2 framework error: {e}")

        return score, issues

    def _gdpr_check_detection(self, detector_cls: Any, category_cls: Any) -> int:
        detector = detector_cls()
        detections = detector.detect_personal_data("John Doe, email: john@example.com, IP: 192.168.1.1")
        assert len(detections) >= MIN_DETECTIONS
        categories = [category for category, _ in detections]
        assert category_cls.PERSONAL_DATA in categories or category_cls.ONLINE_IDENTIFIERS in categories
        logger.info("✅ GDPR personal data detection works correctly")
        return 20

    def _gdpr_check_storage(self, storage_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                storage_cls(db_path=tmp.name)
                assert os.path.exists(tmp.name)
                logger.info("✅ GDPR storage works correctly")
            finally:
                os.unlink(tmp.name)
        return 15

    def _gdpr_check_processing(self, validator_cls: Any, storage_cls: Any, legal_basis_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                is_compliant, violations = validator.validate_data_processing(
                    data="User John Doe, email: john@example.com",
                    purpose=ProcessingPurpose.SERVICE_PROVISION,
                    legal_basis=legal_basis_cls.CONSENT,
                    data_subject_id="subject_123",
                )
                assert isinstance(is_compliant, bool)
                assert isinstance(violations, list)
                logger.info("✅ GDPR data processing validation works correctly")
            finally:
                os.unlink(tmp.name)
        return 20

    def _gdpr_check_dsr(self, validator_cls: Any, storage_cls: Any, right_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                request = DataSubjectRequest(
                    request_id="req_123",
                    data_subject_id="subject_123",
                    request_type=right_cls.ACCESS,
                    request_date=datetime.now(UTC),
                    status="pending",
                    completed_date=None,
                    response_data=None,
                    verification_method="email",
                )
                response = validator.process_data_subject_request(request)
                assert "request_id" in response
                assert "status" in response
                logger.info("✅ GDPR data subject request processing works correctly")
            finally:
                os.unlink(tmp.name)
        return 20

    def _gdpr_check_report(self, validator_cls: Any, storage_cls: Any) -> int:
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            try:
                validator = validator_cls(storage=storage_cls(db_path=tmp.name))
                report = validator.generate_gdpr_compliance_report()
                assert report.assessment_id is not None
                assert 0 <= report.compliance_score <= MAX_SCORE
                assert 0 <= report.consent_compliance <= MAX_SCORE
                assert 0 <= report.data_protection_compliance <= MAX_SCORE
                assert 0 <= report.rights_fulfillment_rate <= MAX_SCORE
                logger.info("✅ GDPR compliance reporting works correctly")
            finally:
                os.unlink(tmp.name)
        return 15

    def validate_task_2_3_gdpr(self) -> tuple[int, list[str]]:
        """Validate Task 2.3: GDPR Compliance Framework"""
        logger.info("Validating Task 2.3: GDPR Compliance Framework")
        score = 0
        issues: list[str] = []

        try:
            try:
                from gdpr_validator import (
                    DataCategory,
                    DataSubjectRight,
                    GDPRStorage,
                    GDPRValidator,
                    LegalBasis,
                    PersonalDataDetector,
                )

                score += 10
                logger.info("✅ GDPR framework imports successfully")
            except ImportError as e:
                issues.append(f"GDPR framework import failed: {e}")
                return score, issues

            score += self._run_check_group(
                [
                    (
                        "GDPR personal data detection",
                        lambda: self._gdpr_check_detection(PersonalDataDetector, DataCategory),
                    ),
                    ("GDPR storage", lambda: self._gdpr_check_storage(GDPRStorage)),
                    (
                        "GDPR data processing validation",
                        lambda: self._gdpr_check_processing(GDPRValidator, GDPRStorage, LegalBasis),
                    ),
                    (
                        "GDPR data subject request processing",
                        lambda: self._gdpr_check_dsr(GDPRValidator, GDPRStorage, DataSubjectRight),
                    ),
                    ("GDPR compliance reporting", lambda: self._gdpr_check_report(GDPRValidator, GDPRStorage)),
                ],
                issues,
            )
        except Exception as e:
            issues.append(f"Critical GDPR framework error: {e}")

        return score, issues

    def validate_integration(self) -> tuple[int, list[str]]:
        """Validate regulatory compliance integration"""
        logger.info("Validating regulatory compliance integration")

        score = 0
        issues = []

        try:
            # Test 1: All frameworks can be imported together
            try:
                score += 25
                logger.info("✅ All compliance frameworks integrate successfully")
            except ImportError as e:
                issues.append(f"Compliance framework integration failed: {e}")
                return score, issues

            # Test 2: Cross-framework compatibility
            try:
                # Test that frameworks can work with the same data
                test_data = "Patient John Doe, email: john@example.com, SSN: 123-45-6789"

                # HIPAA detection
                hipaa_detections = hipaa_validator.phi_detector.detect_phi(test_data)

                # GDPR detection
                gdpr_detections = gdpr_validator.data_detector.detect_personal_data(test_data)

                # Both should detect personal data
                assert len(hipaa_detections) > 0
                assert len(gdpr_detections) > 0

                score += 25
                logger.info("✅ Cross-framework data detection works correctly")
            except Exception as e:
                issues.append(f"Cross-framework compatibility failed: {e}")

            # Test 3: Unified compliance reporting
            try:
                # Generate reports from all frameworks
                hipaa_report = hipaa_validator.generate_compliance_report()
                soc2_assessment = soc2_validator.generate_soc2_assessment(period_days=1)
                gdpr_report = gdpr_validator.generate_gdpr_compliance_report()

                # All reports should be generated successfully
                assert hipaa_report.assessment_id is not None
                assert soc2_assessment.assessment_id is not None
                assert gdpr_report.assessment_id is not None

                score += 25
                logger.info("✅ Unified compliance reporting works correctly")

                # Stop SOC2 monitoring
                soc2_validator.monitor.stop_monitoring()
            except Exception as e:
                issues.append(f"Unified compliance reporting failed: {e}")

            # Test 4: Performance under load
            try:
                start_time = time.time()

                # Perform multiple compliance checks
                for i in range(10):
                    test_data = f"Test data {i} with email: test{i}@example.com"

                    # Quick validation checks
                    hipaa_validator.phi_detector.detect_phi(test_data)
                    gdpr_validator.data_detector.detect_personal_data(test_data)

                end_time = time.time()
                processing_time = end_time - start_time

                # Should complete within reasonable time (< 5 seconds for 10 checks)
                assert processing_time < MAX_PROCESSING_SECONDS

                score += 25
                logger.info("✅ Compliance frameworks perform well under load")
            except Exception as e:
                issues.append(f"Performance testing failed: {e}")

        except Exception as e:
            issues.append(f"Critical integration error: {e}")

        return score, issues

    def run_validation(self) -> dict[str, Any]:
        """Run complete Phase 2 validation"""
        logger.info("Starting Phase 2 validation...")

        # Validate Task 2.1
        score_2_1, issues_2_1 = self.validate_task_2_1_hipaa()
        self.results["tasks"]["2.1"]["score"] = score_2_1
        self.results["tasks"]["2.1"]["status"] = "passed" if score_2_1 >= TASK_PASS_SCORE else "failed"
        if issues_2_1:
            self.results["critical_issues"].extend([f"Task 2.1: {issue}" for issue in issues_2_1])

        # Validate Task 2.2
        score_2_2, issues_2_2 = self.validate_task_2_2_soc2()
        self.results["tasks"]["2.2"]["score"] = score_2_2
        self.results["tasks"]["2.2"]["status"] = "passed" if score_2_2 >= TASK_PASS_SCORE else "failed"
        if issues_2_2:
            self.results["critical_issues"].extend([f"Task 2.2: {issue}" for issue in issues_2_2])

        # Validate Task 2.3
        score_2_3, issues_2_3 = self.validate_task_2_3_gdpr()
        self.results["tasks"]["2.3"]["score"] = score_2_3
        self.results["tasks"]["2.3"]["status"] = "passed" if score_2_3 >= TASK_PASS_SCORE else "failed"
        if issues_2_3:
            self.results["critical_issues"].extend([f"Task 2.3: {issue}" for issue in issues_2_3])

        # Validate integration
        score_integration, issues_integration = self.validate_integration()
        if issues_integration:
            self.results["critical_issues"].extend([f"Integration: {issue}" for issue in issues_integration])

        # Calculate overall score
        total_score = score_2_1 + score_2_2 + score_2_3 + score_integration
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
        report.append("PHASE 2 VALIDATION REPORT")
        report.append("Regulatory Compliance Implementation")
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
            report.append("✅ Phase 2 implementation is ENTERPRISE READY")
            report.append("✅ All regulatory compliance frameworks are operational")
            report.append("✅ Ready to proceed to Phase 3")
        else:
            report.append("❌ Phase 2 implementation is NOT enterprise ready")
            report.append("❌ Critical issues must be resolved")
            report.append("❌ Do NOT proceed to Phase 3 until issues are fixed")

        report.append("=" * 80)

        return "\n".join(report)


def main():
    """Main validation function"""

    # Add current directory to path for imports
    current_dir = Path(__file__).parent
    sys.path.insert(0, str(current_dir))

    # Run validation
    validator = Phase2Validator()
    results = validator.run_validation()

    # Generate and display report
    report = validator.generate_report()

    # Save results to file
    results_file = current_dir / "phase2_validation_results.json"
    with open(results_file, "w") as f:
        json.dump(results, f, indent=2)

    report_file = current_dir / "phase2_validation_report.txt"
    with open(report_file, "w") as f:
        f.write(report)

    # Exit with appropriate code
    exit_code = 0 if results["enterprise_ready"] else 1
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
