#!/bin/bash
# Export script for pdf_reports
# Format: pdf
# Use case: formal_reporting

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run monitoring/operational_dashboard_system.py --export-pdf-reports
