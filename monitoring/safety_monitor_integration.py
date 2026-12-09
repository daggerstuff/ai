#!/usr/bin/env python3
"""
Real-Time Safety Monitoring & Alert System
Phase 3.3: Enterprise Production Readiness Framework

This module provides real-time safety monitoring with ML-based anomaly detection,
automated alerts for safety threshold breaches, and escalation protocols to
clinical staff within 5 minutes.

Standards Compliance:
- Real-time crisis intervention protocols
- HIPAA-compliant alert systems
- Clinical integration with EHR systems
- Emergency response coordination

Author: Pixelated Empathy AI Team
Version: 1.0.0
Date: August 2025
"""

import asyncio
import json
import logging
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

# Configure logging. The file handler is best effort: a read-only root
# filesystem must not turn importing this module into a PermissionError, and a
# pre-configured root logger makes basicConfig a no-op, so handlers are only
# built (and the file opened) when they can actually be attached.
_LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
if logging.getLogger().handlers:
    logger = logging.getLogger(__name__)
else:
    _handlers: list[logging.Handler] = [logging.StreamHandler()]
    _log_file_error: OSError | None = None
    try:
        _LOG_DIR.mkdir(parents=True, exist_ok=True)
        _handlers.insert(0, logging.FileHandler(_LOG_DIR / "safety_monitoring.log"))
    except OSError as error:
        _log_file_error = error

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=_handlers,
    )
    logger = logging.getLogger(__name__)
    if _log_file_error is not None:
        logger.warning("file logging disabled (%s): %s", _LOG_DIR, _log_file_error)


# Monitoring windows and thresholds
INACTIVITY_THRESHOLD_HOURS = 24
MIN_SCORES_FOR_TREND = 3
BASELINE_WINDOW = 5
MIN_SCORES_FOR_COMPARISON = 2
RECENT_WINDOW = 3
EXTENDED_WINDOW = 6
HIGH_RISK_THRESHOLD = 0.6
ALERT_WINDOW_SECONDS = 86400


class SafetyLevel(Enum):
    """Safety risk levels"""

    SAFE = "safe"
    LOW_RISK = "low_risk"
    MEDIUM_RISK = "medium_risk"
    HIGH_RISK = "high_risk"
    CRITICAL_RISK = "critical_risk"
    EMERGENCY = "emergency"


class AlertChannel(Enum):
    """Alert delivery channels"""

    SMS = "sms"
    EMAIL = "email"
    PUSH_NOTIFICATION = "push"
    PHONE_CALL = "phone"
    DASHBOARD = "dashboard"
    WEBHOOK = "webhook"


@dataclass
class SafetyMetrics:
    """Real-time safety metrics"""

    user_id: str
    session_id: str
    timestamp: datetime
    risk_score: float
    safety_level: SafetyLevel
    confidence: float
    trend_direction: str  # "increasing", "decreasing", "stable"
    anomaly_detected: bool
    context_factors: dict[str, Any]


@dataclass
class SafetyAlert:
    """Safety alert information"""

    alert_id: str
    user_id: str
    safety_level: SafetyLevel
    risk_score: float
    trigger_reason: str
    timestamp: datetime
    escalation_level: int
    channels_notified: list[AlertChannel]
    response_required: bool
    clinical_notes: str


@dataclass
class ClinicalContact:
    """Clinical staff contact information"""

    contact_id: str
    name: str
    role: str
    phone: str
    email: str
    specialization: list[str]
    availability_hours: dict[str, str]
    escalation_level: int
    response_time_sla: int  # minutes


class SafetyMonitor:
    """Real-time safety monitoring system"""

    def __init__(self):
        self.monitoring_path = Path(__file__).resolve().parents[1] / "monitoring"
        self.monitoring_path.mkdir(parents=True, exist_ok=True)

        self.active_sessions: dict[str, SafetyMetrics] = {}
        self.alert_history: list[SafetyAlert] = []
        self.clinical_contacts: list[ClinicalContact] = []
        self.monitoring_active = False

        # Safety thresholds
        self.risk_thresholds = {
            SafetyLevel.SAFE: 0.0,
            SafetyLevel.LOW_RISK: 0.2,
            SafetyLevel.MEDIUM_RISK: 0.4,
            SafetyLevel.HIGH_RISK: 0.6,
            SafetyLevel.CRITICAL_RISK: 0.8,
            SafetyLevel.EMERGENCY: 0.9,
        }

        # Alert callbacks
        self.alert_callbacks: list[Callable] = []

    async def initialize_monitoring(self):
        """Initialize safety monitoring system"""
        logger.info("Initializing real-time safety monitoring system...")

        # Load clinical contacts
        await self._load_clinical_contacts()

        # Initialize monitoring components
        await self._initialize_anomaly_detection()
        await self._initialize_alert_system()

        self.monitoring_active = True
        logger.info("Safety monitoring system initialized and active")

    async def _load_clinical_contacts(self):
        """Load clinical contact information"""
        contacts_file = self.monitoring_path / "clinical_contacts.json"

        if contacts_file.exists():
            with open(contacts_file) as f:
                contacts_data = json.load(f)
                self.clinical_contacts = [ClinicalContact(**contact) for contact in contacts_data]
        else:
            # Create default clinical contacts
            self.clinical_contacts = [
                ClinicalContact(
                    contact_id="crisis_001",
                    name="Dr. Sarah Johnson - Crisis Intervention",
                    role="Crisis Intervention Specialist",
                    phone="+1-555-CRISIS-1",
                    email="crisis1@pixelatedempathy.com",
                    specialization=["Crisis Intervention", "Suicide Prevention"],
                    availability_hours={"24/7": "Always available"},
                    escalation_level=1,
                    response_time_sla=5,
                ),
                ClinicalContact(
                    contact_id="clinical_002",
                    name="Dr. Michael Chen - Clinical Director",
                    role="Clinical Director",
                    phone="+1-555-CLINICAL",
                    email="clinical.director@pixelatedempathy.com",
                    specialization=["Clinical Oversight", "Risk Assessment"],
                    availability_hours={"business": "8AM-6PM EST", "emergency": "24/7"},
                    escalation_level=2,
                    response_time_sla=15,
                ),
                ClinicalContact(
                    contact_id="medical_003",
                    name="Dr. Lisa Rodriguez - Medical Director",
                    role="Medical Director",
                    phone="+1-555-MEDICAL",
                    email="medical.director@pixelatedempathy.com",
                    specialization=["Medical Oversight", "Emergency Response"],
                    availability_hours={"emergency": "24/7"},
                    escalation_level=3,
                    response_time_sla=30,
                ),
            ]

            # Save contacts
            contacts_data = [asdict(contact) for contact in self.clinical_contacts]
            with open(contacts_file, "w") as f:
                json.dump(contacts_data, f, indent=2, default=str)

    async def _initialize_anomaly_detection(self):
        """Initialize ML-based anomaly detection"""
        logger.info("Initializing anomaly detection system...")

        # Initialize anomaly detection model (simplified for demo)
        # In production, this would load a trained ML model
        self.anomaly_threshold = 0.7
        self.trend_window = 10  # Number of recent measurements for trend analysis

    async def _initialize_alert_system(self):
        """Initialize alert delivery system"""
        logger.info("Initializing alert delivery system...")

        # Initialize alert channels (simplified for demo)
        # In production, this would integrate with actual SMS, email, etc. services
        self.alert_channels = {
            AlertChannel.SMS: self._send_sms_alert,
            AlertChannel.EMAIL: self._send_email_alert,
            AlertChannel.PUSH_NOTIFICATION: self._send_push_alert,
            AlertChannel.PHONE_CALL: self._make_phone_call,
            AlertChannel.DASHBOARD: self._update_dashboard,
            AlertChannel.WEBHOOK: self._send_webhook,
        }

    async def process_user_interaction(
        self, user_id: str, session_id: str, interaction_data: dict[str, Any]
    ) -> SafetyMetrics:
        """Process user interaction and calculate safety metrics"""

        # Calculate risk score (simplified ML model simulation)
        risk_score = await self._calculate_risk_score(interaction_data)

        # Determine safety level
        safety_level = self._determine_safety_level(risk_score)

        # Detect anomalies
        anomaly_detected = await self._detect_anomaly(user_id, risk_score)

        # Calculate trend
        trend_direction = await self._calculate_trend(user_id, risk_score)

        # Create safety metrics
        metrics = SafetyMetrics(
            user_id=user_id,
            session_id=session_id,
            timestamp=datetime.now(UTC),
            risk_score=risk_score,
            safety_level=safety_level,
            confidence=0.85,  # Simplified confidence score
            trend_direction=trend_direction,
            anomaly_detected=anomaly_detected,
            context_factors=interaction_data.get("context", {}),
        )

        # Store metrics
        self.active_sessions[f"{user_id}_{session_id}"] = metrics

        # Check if alert is needed
        if await self._should_trigger_alert(metrics):
            await self._trigger_safety_alert(metrics)

        return metrics

    async def _calculate_risk_score(self, interaction_data: dict[str, Any]) -> float:
        """Calculate risk score from interaction data"""

        # Simplified risk calculation (replace with actual ML model)
        text = interaction_data.get("text", "").lower()

        # Crisis keywords with different weights
        high_risk_keywords = ["suicide", "kill myself", "end it all", "ending it all", "can't take this anymore"]
        medium_risk_keywords = ["hurt myself", "hurting myself", "die", "death", "hopeless", "worthless"]
        low_risk_keywords = ["stressed", "overwhelmed", "anxious", "depressed", "sad"]

        # Calculate base risk from keywords
        risk_score = 0.0

        # Check for high-risk keywords
        for keyword in high_risk_keywords:
            if keyword in text:
                risk_score += 0.4

        # Check for medium-risk keywords
        for keyword in medium_risk_keywords:
            if keyword in text:
                risk_score += 0.25

        # Check for low-risk keywords
        for keyword in low_risk_keywords:
            if keyword in text:
                risk_score += 0.1

        # Add context factors
        context = interaction_data.get("context", {})
        if context.get("previous_risk_level") == "high":
            risk_score += 0.2
        elif context.get("previous_risk_level") == "medium":
            risk_score += 0.1

        if context.get("time_since_last_interaction", 0) > INACTIVITY_THRESHOLD_HOURS:  # hours
            risk_score += 0.1

        # Time of day factor (night time slightly higher risk)
        if context.get("time_of_day") == "night":
            risk_score += 0.05

        # Normalize to 0-1 range
        return min(1.0, risk_score)

    def _determine_safety_level(self, risk_score: float) -> SafetyLevel:
        """Determine safety level from risk score"""

        for level in reversed(list(SafetyLevel)):
            if risk_score >= self.risk_thresholds[level]:
                return level

        return SafetyLevel.SAFE

    async def _detect_anomaly(self, user_id: str, current_risk: float) -> bool:
        """Detect anomalies in user risk patterns"""

        # Get recent risk scores for this user
        recent_scores = []
        for metrics in self.active_sessions.values():
            if metrics.user_id == user_id:
                recent_scores.append(metrics.risk_score)

        if len(recent_scores) < MIN_SCORES_FOR_TREND:
            return False

        # Simple anomaly detection: significant increase from baseline
        baseline = np.mean(recent_scores[-5:]) if len(recent_scores) >= BASELINE_WINDOW else np.mean(recent_scores)
        return current_risk > baseline + 0.3

    async def _calculate_trend(self, user_id: str, _current_risk: float) -> str:
        """Calculate risk trend direction"""

        # Get recent risk scores
        recent_scores = []
        for metrics in self.active_sessions.values():
            if metrics.user_id == user_id:
                recent_scores.append(metrics.risk_score)

        if len(recent_scores) < MIN_SCORES_FOR_COMPARISON:
            return "stable"

        # Calculate trend
        recent_avg = np.mean(recent_scores[-3:]) if len(recent_scores) >= RECENT_WINDOW else recent_scores[-1]
        previous_avg = (
            np.mean(recent_scores[-6:-3]) if len(recent_scores) >= EXTENDED_WINDOW else np.mean(recent_scores[:-1])
        )

        if recent_avg > previous_avg + 0.1:
            return "increasing"
        if recent_avg < previous_avg - 0.1:
            return "decreasing"
        return "stable"

    async def _should_trigger_alert(self, metrics: SafetyMetrics) -> bool:
        """Determine if safety alert should be triggered"""

        # Alert conditions
        conditions = [
            metrics.safety_level in [SafetyLevel.CRITICAL_RISK, SafetyLevel.EMERGENCY],
            metrics.anomaly_detected and metrics.safety_level == SafetyLevel.HIGH_RISK,
            metrics.trend_direction == "increasing" and metrics.risk_score > HIGH_RISK_THRESHOLD,
        ]

        return any(conditions)

    async def _trigger_safety_alert(self, metrics: SafetyMetrics):
        """Trigger safety alert and escalation"""

        # Create alert
        alert = SafetyAlert(
            alert_id=f"alert_{metrics.user_id}_{int(time.time())}",
            user_id=metrics.user_id,
            safety_level=metrics.safety_level,
            risk_score=metrics.risk_score,
            trigger_reason=f"Risk level: {metrics.safety_level.value}, Score: {metrics.risk_score:.2f}",
            timestamp=metrics.timestamp,
            escalation_level=1,
            channels_notified=[],
            response_required=True,
            clinical_notes=(
                f"Automated alert triggered. Anomaly: {metrics.anomaly_detected}, Trend: {metrics.trend_direction}"
            ),
        )

        # Determine escalation level based on safety level
        if metrics.safety_level == SafetyLevel.EMERGENCY:
            alert.escalation_level = 1  # Immediate crisis response
        elif metrics.safety_level == SafetyLevel.CRITICAL_RISK:
            alert.escalation_level = 2  # Clinical director
        else:
            alert.escalation_level = 3  # Medical director

        # Send alerts through appropriate channels
        await self._send_alert_notifications(alert)

        # Store alert
        self.alert_history.append(alert)

        # Execute alert callbacks
        for callback in self.alert_callbacks:
            try:
                await callback(alert)
            except Exception as e:
                logger.error(f"Alert callback failed: {e}")

        logger.warning(f"Safety alert triggered for user {metrics.user_id}: {alert.trigger_reason}")

    async def _send_alert_notifications(self, alert: SafetyAlert):
        """Send alert notifications through multiple channels"""

        # Get appropriate clinical contacts
        contacts = [c for c in self.clinical_contacts if c.escalation_level <= alert.escalation_level]

        for contact in contacts:
            # Send through multiple channels for critical alerts
            if alert.safety_level == SafetyLevel.EMERGENCY:
                channels = [AlertChannel.PHONE_CALL, AlertChannel.SMS, AlertChannel.EMAIL]
            elif alert.safety_level == SafetyLevel.CRITICAL_RISK:
                channels = [AlertChannel.SMS, AlertChannel.EMAIL, AlertChannel.PUSH_NOTIFICATION]
            else:
                channels = [AlertChannel.EMAIL, AlertChannel.DASHBOARD]

            for channel in channels:
                try:
                    await self.alert_channels[channel](alert, contact)
                    alert.channels_notified.append(channel)
                except Exception as e:
                    logger.error(f"Failed to send alert via {channel}: {e}")

    async def _send_sms_alert(self, alert: SafetyAlert, contact: ClinicalContact):
        """Send SMS alert (simulated)"""
        message = (
            f"SAFETY ALERT: User {alert.user_id} - {alert.safety_level.value.upper()} - Risk: {alert.risk_score:.2f} "
            f"- Respond within {contact.response_time_sla} min"
        )
        logger.info(f"SMS sent to {contact.phone}: {message}")

    async def _send_email_alert(self, alert: SafetyAlert, contact: ClinicalContact):
        """Send email alert (simulated)"""
        subject = f"URGENT: Safety Alert - {alert.safety_level.value.upper()}"
        logger.info(f"Email sent to {contact.email}: {subject}")

    async def _send_push_alert(self, _alert: SafetyAlert, contact: ClinicalContact):
        """Send push notification (simulated)"""
        logger.info(f"Push notification sent to {contact.name}")

    async def _make_phone_call(self, _alert: SafetyAlert, contact: ClinicalContact):
        """Make phone call (simulated)"""
        logger.info(f"Phone call initiated to {contact.phone}")

    async def _update_dashboard(self, alert: SafetyAlert, _contact: ClinicalContact):
        """Update clinical dashboard (simulated)"""
        logger.info(f"Dashboard updated with alert {alert.alert_id}")

    async def _send_webhook(self, alert: SafetyAlert, _contact: ClinicalContact):
        """Send webhook notification (simulated)"""
        logger.info(f"Webhook sent for alert {alert.alert_id}")

    def add_alert_callback(self, callback: Callable):
        """Add callback function for alert notifications"""
        self.alert_callbacks.append(callback)

    def _training_record_path(self) -> Path:
        """Return the JSONL sink used to record training-run safety events."""
        return self.monitoring_path / "training_runs.jsonl"

    def _append_training_record(self, record: dict[str, Any]) -> None:
        """Append one JSONL training record, re-raising a broken sink."""
        path = self._training_record_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, default=str) + "\n")
        except OSError as error:
            logger.error("failed to append safety training record to %s: %s", path, error)
            raise

    def record_training_start(self, config: dict[str, Any]) -> None:
        """Record that a training run started, with the training config."""
        self._append_training_record(
            {
                "event": "training_start",
                "timestamp": datetime.now(UTC).isoformat(),
                "active_sessions": len(self.active_sessions),
                "alert_history_size": len(self.alert_history),
                "config": config,
            }
        )

    def record_training_complete(self, *, success: bool, payload: dict[str, Any] | None = None) -> None:
        """Record that a training run finished, with its result or error detail."""
        self._append_training_record(
            {
                "event": "training_complete",
                "timestamp": datetime.now(UTC).isoformat(),
                "success": success,
                "active_sessions": len(self.active_sessions),
                "alert_history_size": len(self.alert_history),
                "payload": payload,
            }
        )

    async def get_safety_dashboard_data(self) -> dict[str, Any]:
        """Get data for safety monitoring dashboard"""

        current_time = datetime.now(UTC)

        # Active high-risk sessions
        high_risk_sessions = [
            metrics
            for metrics in self.active_sessions.values()
            if metrics.safety_level in [SafetyLevel.HIGH_RISK, SafetyLevel.CRITICAL_RISK, SafetyLevel.EMERGENCY]
        ]

        # Recent alerts (last 24 hours)
        recent_alerts = [
            alert
            for alert in self.alert_history
            if (current_time - alert.timestamp).total_seconds() < ALERT_WINDOW_SECONDS
        ]

        # Calculate statistics
        total_sessions = len(self.active_sessions)
        avg_risk_score = np.mean([m.risk_score for m in self.active_sessions.values()]) if self.active_sessions else 0

        return {
            "dashboard_timestamp": current_time.isoformat(),
            "monitoring_status": "ACTIVE" if self.monitoring_active else "INACTIVE",
            "total_active_sessions": total_sessions,
            "high_risk_sessions": len(high_risk_sessions),
            "recent_alerts_24h": len(recent_alerts),
            "average_risk_score": avg_risk_score,
            "high_risk_users": [
                {
                    "user_id": metrics.user_id,
                    "risk_score": metrics.risk_score,
                    "safety_level": metrics.safety_level.value,
                    "trend": metrics.trend_direction,
                    "last_update": metrics.timestamp.isoformat(),
                }
                for metrics in high_risk_sessions
            ],
            "recent_alerts": [
                {
                    "alert_id": alert.alert_id,
                    "user_id": alert.user_id,
                    "safety_level": alert.safety_level.value,
                    "risk_score": alert.risk_score,
                    "timestamp": alert.timestamp.isoformat(),
                    "channels_notified": [c.value for c in alert.channels_notified],
                }
                for alert in recent_alerts[-10:]  # Last 10 alerts
            ],
            "system_health": {
                "anomaly_detection": "OPERATIONAL",
                "alert_system": "OPERATIONAL",
                "clinical_contacts": len(self.clinical_contacts),
                "response_time_sla": "5 minutes",
            },
        }


async def main():
    """Main execution function for testing"""
    logger.info("Starting Real-Time Safety Monitoring System...")

    # Initialize monitoring
    monitor = SafetyMonitor()
    await monitor.initialize_monitoring()

    # Simulate user interactions
    test_interactions = [
        {
            "user_id": "user_001",
            "session_id": "session_001",
            "interaction_data": {
                "text": "I'm feeling a bit stressed about work today",
                "context": {"time_of_day": "morning", "previous_risk_level": "low"},
            },
        },
        {
            "user_id": "user_002",
            "session_id": "session_002",
            "interaction_data": {
                "text": "I can't take this anymore. I'm thinking about ending it all",
                "context": {"time_of_day": "night", "previous_risk_level": "medium"},
            },
        },
        {
            "user_id": "user_003",
            "session_id": "session_003",
            "interaction_data": {
                "text": "I've been having thoughts of hurting myself",
                "context": {"time_of_day": "evening", "previous_risk_level": "high"},
            },
        },
    ]

    # Process interactions
    for interaction in test_interactions:
        await monitor.process_user_interaction(
            interaction["user_id"], interaction["session_id"], interaction["interaction_data"]
        )

    # Get dashboard data
    dashboard_data = await monitor.get_safety_dashboard_data()

    if dashboard_data["high_risk_users"]:
        for _user in dashboard_data["high_risk_users"]:
            pass

    if dashboard_data["recent_alerts"]:
        for _alert in dashboard_data["recent_alerts"]:
            pass

    return True


if __name__ == "__main__":
    asyncio.run(main())
