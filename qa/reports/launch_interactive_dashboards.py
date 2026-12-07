#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[2]))

from qa.reports.interactive_dashboard_system import InteractiveDashboardSystem

if __name__ == "__main__":
    dashboard = InteractiveDashboardSystem()
    dashboard.setup_flask_routes()
    dashboard.app.run(host="0.0.0.0", port=5000, debug=False)
