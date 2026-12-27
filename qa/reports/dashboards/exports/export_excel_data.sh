#!/bin/bash
# Export script for excel_data
# Format: xlsx
# Use case: data_analysis

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run monitoring/operational_dashboard_system.py --export-excel-data
