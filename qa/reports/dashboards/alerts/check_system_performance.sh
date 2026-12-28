#!/bin/bash
# Alert monitoring script for system_performance
# Threshold: response_time > 10s
# Severity: medium

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run qa/reports/operational_dashboard_system.py --check-system-performance
