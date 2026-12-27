#!/bin/bash
# Alert monitoring script for processing_errors
# Threshold: error_rate > 5%
# Severity: medium

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run qa/reports/operational_dashboard_system.py --check-processing-errors
