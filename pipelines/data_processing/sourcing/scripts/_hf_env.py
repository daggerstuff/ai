"""Set HF cache env vars before any HF/datasets imports (import-time side effect)."""

import os
from pathlib import Path

_HF_CACHE = str(Path(__file__).resolve().parents[2] / "data" / "raw" / ".hf_cache")
os.environ.setdefault("HF_HOME", _HF_CACHE)
os.environ.setdefault("HF_HUB_CACHE", str(Path(_HF_CACHE) / "hub"))
