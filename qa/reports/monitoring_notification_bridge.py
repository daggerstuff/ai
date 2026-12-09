#!/usr/bin/env python3
"""
from pathlib import Path
Monitoring-Notification Bridge for Pixelated Empathy AI
Integrates the notification system with existing monitoring infrastructure
"""

import asyncio
import json
import logging
import operator as op
import os
import sqlite3
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from notification_integrations import (
    NotificationManager,
    NotificationPriority,
)

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertRuleSpec:
    """Definition of a monitoring alert rule."""

    rule_name: str
    metric_name: str
    threshold: float
    operator: str
    priority: str
    cooldown_minutes: int = 15


@dataclass(frozen=True)
class AlertTriggerContext:
    """Metric context passed when triggering an alert."""

    rule_name: str
    metric_name: str
    value: float
    threshold: float
    operator: str
    priority: str
    service_name: str
    timestamp: str


@dataclass(frozen=True)
class AlertHistoryEntry:
    """Persisted record of a triggered alert."""

    alert_id: str
    rule_name: str
    title: str
    message: str
    priority: str
    results: dict
    metadata: dict


_COMPARISON_OPS = {
    ">": op.gt,
    "<": op.lt,
    ">=": op.ge,
    "<=": op.le,
    "==": op.eq,
    "!=": op.ne,
}


class MonitoringBridge:
    """Bridge between monitoring systems and notification channels"""

    def __init__(self, config_path: str | None = None):
        self.notification_manager = NotificationManager(config_path)
        self.monitoring_db_path = str(_PROJECT_ROOT / "ai" / "monitoring" / "monitoring.db")
        self.alert_history_db_path = str(_PROJECT_ROOT / "ai" / "monitoring" / "alert_history.db")
        self.last_check_time = datetime.now(UTC)
        self.alert_cooldowns = {}  # Prevent alert spam
        self.setup_databases()

    def setup_databases(self):
        """Initialize monitoring and alert history databases"""
        # Create monitoring database if it doesn't exist
        os.makedirs(os.path.dirname(self.monitoring_db_path), exist_ok=True)

        with sqlite3.connect(self.monitoring_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS system_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    metric_unit TEXT,
                    service_name TEXT,
                    status TEXT DEFAULT 'normal'
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS alert_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_name TEXT UNIQUE NOT NULL,
                    metric_name TEXT NOT NULL,
                    threshold_value REAL NOT NULL,
                    comparison_operator TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    cooldown_minutes INTEGER DEFAULT 15,
                    enabled BOOLEAN DEFAULT 1,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)

        # Create alert history database
        with sqlite3.connect(self.alert_history_db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS alert_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT UNIQUE NOT NULL,
                    rule_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    channels TEXT NOT NULL,
                    triggered_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    resolved_at DATETIME,
                    status TEXT DEFAULT 'active',
                    metadata TEXT
                )
            """)

            conn.execute("""
                CREATE TABLE IF NOT EXISTS notification_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    success BOOLEAN NOT NULL,
                    sent_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    error_message TEXT,
                    FOREIGN KEY (alert_id) REFERENCES alert_history (alert_id)
                )
            """)

    def add_alert_rule(self, rule: AlertRuleSpec):
        """Add a new alert rule"""
        with sqlite3.connect(self.monitoring_db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO alert_rules
                (rule_name, metric_name, threshold_value, comparison_operator, priority, cooldown_minutes)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                (
                    rule.rule_name,
                    rule.metric_name,
                    rule.threshold,
                    rule.operator,
                    rule.priority,
                    rule.cooldown_minutes,
                ),
            )

        logger.info(f"Added alert rule: {rule.rule_name}")

    def setup_default_alert_rules(self):
        """Setup default monitoring alert rules"""
        default_rules = [
            # CPU Usage Rules
            AlertRuleSpec("high_cpu_usage", "cpu_usage_percent", 85.0, ">", "medium", 10),
            AlertRuleSpec("critical_cpu_usage", "cpu_usage_percent", 95.0, ">", "high", 5),
            # Memory Usage Rules
            AlertRuleSpec("high_memory_usage", "memory_usage_percent", 80.0, ">", "medium", 10),
            AlertRuleSpec("critical_memory_usage", "memory_usage_percent", 90.0, ">", "high", 5),
            # Disk Usage Rules
            AlertRuleSpec("high_disk_usage", "disk_usage_percent", 85.0, ">", "medium", 30),
            AlertRuleSpec("critical_disk_usage", "disk_usage_percent", 95.0, ">", "high", 15),
            # Processing Queue Rules
            AlertRuleSpec("large_processing_queue", "queue_size", 1000, ">", "medium", 15),
            AlertRuleSpec("critical_processing_queue", "queue_size", 5000, ">", "high", 10),
            # Error Rate Rules
            AlertRuleSpec("high_error_rate", "error_rate_percent", 5.0, ">", "medium", 10),
            AlertRuleSpec("critical_error_rate", "error_rate_percent", 15.0, ">", "high", 5),
            # Response Time Rules
            AlertRuleSpec("slow_response_time", "avg_response_time_ms", 2000, ">", "medium", 15),
            AlertRuleSpec("critical_response_time", "avg_response_time_ms", 5000, ">", "high", 10),
            # Database Connection Rules
            AlertRuleSpec("low_db_connections", "available_db_connections", 10, "<", "medium", 20),
            AlertRuleSpec("critical_db_connections", "available_db_connections", 5, "<", "high", 10),
            # Worker Process Rules
            AlertRuleSpec("few_active_workers", "active_worker_count", 2, "<", "medium", 15),
            AlertRuleSpec("no_active_workers", "active_worker_count", 1, "<", "critical", 5),
        ]

        for rule in default_rules:
            self.add_alert_rule(rule)

        logger.info(f"Setup {len(default_rules)} default alert rules")

    def record_metric(
        self,
        metric_name: str,
        value: float,
        unit: str | None = None,
        service_name: str | None = None,
        status: str = "normal",
    ):
        """Record a system metric"""
        with sqlite3.connect(self.monitoring_db_path) as conn:
            conn.execute(
                """
                INSERT INTO system_metrics
                (metric_name, metric_value, metric_unit, service_name, status)
                VALUES (?, ?, ?, ?, ?)
            """,
                (metric_name, value, unit, service_name, status),
            )

    async def check_alert_conditions(self):
        """Check all alert conditions and trigger notifications if needed"""
        with sqlite3.connect(self.monitoring_db_path) as conn:
            # Get all enabled alert rules
            rules = conn.execute("""
                SELECT rule_name, metric_name, threshold_value, comparison_operator,
                       priority, cooldown_minutes
                FROM alert_rules
                WHERE enabled = 1
            """).fetchall()

            if not rules:
                return

            # Batch fetch latest metrics to avoid N+1 queries
            metric_names = list({rule[1] for rule in rules})
            placeholders = ",".join("?" * len(metric_names))

            # Use subquery to ensure metric_value and service_name match the MAX(timestamp) row
            query = f"""
                SELECT sm.metric_name, sm.metric_value, sm.timestamp, sm.service_name
                FROM system_metrics sm
                JOIN (
                    SELECT metric_name, MAX(timestamp) AS max_ts
                    FROM system_metrics
                    WHERE metric_name IN ({placeholders})
                    GROUP BY metric_name
                ) latest ON latest.metric_name = sm.metric_name
                         AND latest.max_ts = sm.timestamp
            """
            latest_metrics_rows = conn.execute(query, metric_names).fetchall()
            latest_metrics = {row[0]: (row[1], row[2], row[3]) for row in latest_metrics_rows}

            for rule in rules:
                rule_name, metric_name, threshold, operator, priority, cooldown = rule

                # Check if rule is in cooldown
                if self._is_in_cooldown(rule_name, cooldown):
                    continue

                # Get latest metric value
                latest_metric = latest_metrics.get(metric_name)

                if not latest_metric:
                    continue

                value, timestamp, service_name = latest_metric

                # Check if alert condition is met
                if self._evaluate_condition(value, threshold, operator):
                    await self._trigger_alert(
                        AlertTriggerContext(
                            rule_name=rule_name,
                            metric_name=metric_name,
                            value=value,
                            threshold=threshold,
                            operator=operator,
                            priority=priority,
                            service_name=service_name,
                            timestamp=timestamp,
                        )
                    )

    def _is_in_cooldown(self, rule_name: str, cooldown_minutes: int) -> bool:
        """Check if alert rule is in cooldown period"""
        if rule_name not in self.alert_cooldowns:
            return False

        last_alert_time = self.alert_cooldowns[rule_name]
        cooldown_period = timedelta(minutes=cooldown_minutes)

        return datetime.now(UTC) - last_alert_time < cooldown_period

    def _evaluate_condition(self, value: float, threshold: float, operator: str) -> bool:
        """Evaluate alert condition"""
        comparator = _COMPARISON_OPS.get(operator)
        if comparator is None:
            logger.error(f"Unknown operator: {operator}")
            return False
        return comparator(value, threshold)

    async def _trigger_alert(self, context: AlertTriggerContext):
        """Trigger an alert notification"""
        alert_id = f"{context.rule_name}_{int(time.time())}"
        title = f"Alert: {context.rule_name.replace('_', ' ').title()}"

        if context.service_name:
            message = (
                f"Service '{context.service_name}' metric '{context.metric_name}' "
                f"is {context.value} (threshold: {context.operator} {context.threshold})"
            )
        else:
            message = (
                f"System metric '{context.metric_name}' is {context.value} "
                f"(threshold: {context.operator} {context.threshold})"
            )

        try:
            priority_enum = NotificationPriority(context.priority.lower())
        except ValueError:
            priority_enum = NotificationPriority.MEDIUM
            logger.warning(f"Unknown priority '{context.priority}', using MEDIUM")

        metadata = {
            "rule_name": context.rule_name,
            "metric_name": context.metric_name,
            "current_value": context.value,
            "threshold_value": context.threshold,
            "operator": context.operator,
            "service_name": context.service_name,
            "metric_timestamp": context.timestamp,
            "alert_id": alert_id,
        }

        results = await self.notification_manager.send_alert(
            title=title, message=message, priority=priority_enum, metadata=metadata
        )

        self._record_alert_history(
            AlertHistoryEntry(
                alert_id=alert_id,
                rule_name=context.rule_name,
                title=title,
                message=message,
                priority=context.priority,
                results=results,
                metadata=metadata,
            )
        )

        self.alert_cooldowns[context.rule_name] = datetime.now(UTC)
        logger.info(f"Alert triggered: {context.rule_name} (ID: {alert_id})")

    def _record_alert_history(self, entry: AlertHistoryEntry):
        """Record alert in history database"""
        channels_sent = list(entry.results.keys())
        channels_str = ",".join([ch.value for ch in channels_sent])
        metadata_str = json.dumps(entry.metadata)

        with sqlite3.connect(self.alert_history_db_path) as conn:
            conn.execute(
                """
                INSERT INTO alert_history
                (alert_id, rule_name, title, message, priority, channels, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    entry.alert_id,
                    entry.rule_name,
                    entry.title,
                    entry.message,
                    entry.priority,
                    channels_str,
                    metadata_str,
                ),
            )

            # Insert notification results
            conn.executemany(
                """
                INSERT INTO notification_results
                (alert_id, channel, success, error_message)
                VALUES (?, ?, ?, ?)
            """,
                (
                    (
                        entry.alert_id,
                        channel.value,
                        success,
                        None if success else "Failed to send",
                    )
                    for channel, success in entry.results.items()
                ),
            )

    async def process_external_alerts(self, alert_data: dict[str, Any]):
        """Process alerts from external monitoring systems"""

        # Extract alert information
        title = alert_data.get("title", "External Alert")
        message = alert_data.get("message", "No message provided")
        priority = alert_data.get("priority", "medium")
        source = alert_data.get("source", "external")

        # Convert priority
        try:
            priority_enum = NotificationPriority(priority.lower())
        except ValueError:
            priority_enum = NotificationPriority.MEDIUM

        # Add source to metadata
        metadata = alert_data.get("metadata", {})
        metadata["source"] = source
        metadata["external_alert"] = True

        # Send notification
        results = await self.notification_manager.send_alert(
            title=f"[{source.upper()}] {title}",
            message=message,
            priority=priority_enum,
            metadata=metadata,
        )

        logger.info(f"Processed external alert from {source}: {title}")
        return results

    async def start_monitoring_loop(self, check_interval: int = 60):
        """Start the main monitoring loop"""
        logger.info(f"Starting monitoring loop (check interval: {check_interval}s)")

        while True:
            try:
                await self.check_alert_conditions()
                await self.notification_manager.flush_groups()
                await asyncio.sleep(check_interval)
            except Exception as e:
                logger.error(f"Error in monitoring loop: {e}")
                await asyncio.sleep(check_interval)

    def get_alert_history(self, hours: int = 24) -> list[dict]:
        """Get recent alert history"""
        cutoff_time = datetime.now(UTC) - timedelta(hours=hours)

        with sqlite3.connect(self.alert_history_db_path) as conn:
            alerts = conn.execute(
                """
                SELECT alert_id, rule_name, title, message, priority,
                       triggered_at, resolved_at, status, metadata
                FROM alert_history
                WHERE triggered_at > ?
                ORDER BY triggered_at DESC
            """,
                (cutoff_time.isoformat(),),
            ).fetchall()

            result = []
            for alert in alerts:
                alert_dict = {
                    "alert_id": alert[0],
                    "rule_name": alert[1],
                    "title": alert[2],
                    "message": alert[3],
                    "priority": alert[4],
                    "triggered_at": alert[5],
                    "resolved_at": alert[6],
                    "status": alert[7],
                    "metadata": json.loads(alert[8]) if alert[8] else {},
                }
                result.append(alert_dict)

            return result

    def get_system_health_summary(self) -> dict[str, Any]:
        """Get current system health summary"""
        with sqlite3.connect(self.monitoring_db_path) as conn:
            # Get latest metrics for key indicators
            key_metrics = [
                "cpu_usage_percent",
                "memory_usage_percent",
                "disk_usage_percent",
                "queue_size",
                "error_rate_percent",
                "active_worker_count",
            ]

            health_data = {}
            placeholders = ",".join("?" * len(key_metrics))

            # Use subquery to ensure metric_value matches the MAX(timestamp) row
            query = f"""
                SELECT sm.metric_name, sm.metric_value, sm.timestamp
                FROM system_metrics sm
                JOIN (
                    SELECT metric_name, MAX(timestamp) AS max_ts
                    FROM system_metrics
                    WHERE metric_name IN ({placeholders})
                    GROUP BY metric_name
                ) latest ON latest.metric_name = sm.metric_name
                         AND latest.max_ts = sm.timestamp
            """
            rows = conn.execute(query, key_metrics).fetchall()

            for row in rows:
                health_data[row[0]] = {"value": row[1], "timestamp": row[2]}

            # Get alert counts
            recent_alerts = len(self.get_alert_history(hours=1))
            active_alerts = len([a for a in self.get_alert_history(hours=24) if a["status"] == "active"])

            return {
                "metrics": health_data,
                "alerts": {"recent_hour": recent_alerts, "active_24h": active_alerts},
                "timestamp": datetime.now(UTC).isoformat(),
            }


# Example usage and testing
async def example_usage():
    """Example of how to use the monitoring bridge"""

    # Initialize bridge
    bridge = MonitoringBridge()

    # Setup default alert rules
    bridge.setup_default_alert_rules()

    # Record some example metrics
    bridge.record_metric("cpu_usage_percent", 45.2, "%", "api-server")
    bridge.record_metric("memory_usage_percent", 67.8, "%", "api-server")
    bridge.record_metric("queue_size", 234, "items", "processor")
    bridge.record_metric("error_rate_percent", 2.1, "%", "api-server")

    # Simulate high CPU usage to trigger alert
    bridge.record_metric("cpu_usage_percent", 87.5, "%", "api-server")

    # Check for alerts
    await bridge.check_alert_conditions()

    # Process external alert
    external_alert = {
        "title": "Database Connection Pool Exhausted",
        "message": "All database connections are in use. New requests are being queued.",
        "priority": "high",
        "source": "database-monitor",
        "metadata": {"pool_size": 20, "active_connections": 20, "queued_requests": 15},
    }

    await bridge.process_external_alerts(external_alert)

    # Get system health summary
    bridge.get_system_health_summary()

    # Get recent alerts
    recent_alerts = bridge.get_alert_history(hours=1)
    for _alert in recent_alerts:
        pass


if __name__ == "__main__":
    asyncio.run(example_usage())
