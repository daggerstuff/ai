"""Import-time bootstrap for ``run_phase6_smoke.py``.

Puts ``pal_framework`` and ``training/`` on ``sys.path`` regardless of CWD,
reduces HF verbosity, disables WandB prompting, and configures logging — all
before the smoke script's own imports execute.
"""

import logging
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent  # training_corpus/wrapper/pal_framework
_REPO_ROOT = _HERE.parents[2]  # repo root (ai/)
REPO_ROOT = _REPO_ROOT
sys.path.insert(0, str(_HERE))  # pal_framework package
sys.path.insert(0, str(_REPO_ROOT / "training"))  # training/ package

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

logger = logging.getLogger("phase6_smoke")
