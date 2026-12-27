#!/bin/bash
# Export script for csv_exports
# Format: csv
# Use case: data_sharing

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run monitoring/operational_dashboard_system.py --export-csv-exports
