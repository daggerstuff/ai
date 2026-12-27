#!/bin/bash
# Automated monthly_report generation script
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run monitoring/operational_dashboard_system.py --generate-monthly-report
