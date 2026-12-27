#!/bin/bash
# Export script for json_api
# Format: json
# Use case: system_integration

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run qa/reports/operational_dashboard_system.py --export-json-api
