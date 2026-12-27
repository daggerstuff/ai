#!/bin/bash
# Alert monitoring script for quality_degradation
# Threshold: quality_score < 40
# Severity: high

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run qa/reports/operational_dashboard_system.py --check-quality-degradation
