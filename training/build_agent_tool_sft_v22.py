"""Compatibility shim: the v22 layer now lives in agent_tool_sft_chain.

The v22-v27 builders were one override chain, merged into a single module.
This keeps the old import path working.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent_tool_sft_chain as _chain

_layer = _chain.v22


def __getattr__(name: str) -> Any:
    return getattr(_layer, name)


def __dir__() -> list[str]:
    return dir(_layer)
