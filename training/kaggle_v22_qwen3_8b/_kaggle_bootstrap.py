"""Kaggle image bootstrap: top up the ML stack before heavy imports (import-time side effect)."""

import subprocess
import sys
from pathlib import Path

INPUT_ROOT = Path("/kaggle/input")


def install_dependencies() -> None:
    """Kaggle's image predates Qwen3 support, so top the stack up before importing."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--upgrade",
            "transformers>=4.51",
            "peft>=0.14",
            "bitsandbytes>=0.45",
            "accelerate>=1.0",
            "datasets>=3.0",
        ],
        check=True,
    )


if Path("/kaggle/input").exists():
    install_dependencies()
