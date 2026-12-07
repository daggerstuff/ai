"""Pytest setup for qa/reports tests."""

import sys
import types

# clinical_validity_dashboard imports streamlit at module level; it is not
# installed in the test environment, so register a bare stub before collection.
sys.modules.setdefault("streamlit", types.ModuleType("streamlit"))
