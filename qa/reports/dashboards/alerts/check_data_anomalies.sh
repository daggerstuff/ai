#!/bin/bash
# Alert monitoring script for data_anomalies
# Threshold: anomaly_score > 0.8
# Severity: low

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run monitoring/operational_dashboard_system.py --check-data-anomalies
