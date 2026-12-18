"""Regression checks for the exported synthetic agent-tool SFT payload."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ai.training.build_agent_tool_sft import build

EXPECTED_PAYLOAD_COUNT = 960


def test_build_exports_distinct_payloads_for_each_source_row(tmp_path: Path) -> None:
    manifest = build(tmp_path / "release")
    source = tmp_path / "release/train/trajectories.jsonl"
    payloads = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()]
    hashes = {
        hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        for row in payloads
    }

    assert manifest["release_id"] == "pixelated-agent-tool-sft-20261020-v2"
    assert len(payloads) == EXPECTED_PAYLOAD_COUNT
    assert len(hashes) == EXPECTED_PAYLOAD_COUNT
