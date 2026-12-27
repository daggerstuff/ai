#!/bin/bash
# Export script for powerpoint
# Format: pptx
# Use case: executive_presentations

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../../../.."
uv run monitoring/operational_dashboard_system.py --export-powerpoint
