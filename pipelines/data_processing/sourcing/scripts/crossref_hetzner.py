#!/usr/bin/env python3
"""Cross-reference our deduped adapter output against HetznerS3 training data.

Checks how many of our freshly-ingested records already exist in the
existing training datasets on HetznerS3.

Handles multiple HetznerS3 formats:
  - MASTER_TRAINING_SET / stage1: user content is JSON {"conversation": [...]}
  - stage2: user content is JSON with uuid/sessionId (chat log)
  - stage3: user content is JSON with prompt_id/category (scenario)
  - stage4: user content is JSON with tool_result
  - supplementary: plain text user content
  - compiled_dataset: standard ChatML, plain text
  - ULTIMATE_FINAL: no messages array, instructions field
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

MIN_VALUE_CHARS = 20


HETZNER_DIR = Path("ai/data/raw/hetzner")
OUR_DEDUPED = Path("ai/data/raw/deduped/all_deduped.jsonl")
OUTPUT_DIR = Path("ai/data/raw/deduped")


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def _hash_text(*parts: str) -> str:
    """Hash normalized text parts."""
    joined = "\n".join(_normalize(p) for p in parts if p)
    return hashlib.sha256(joined.encode()).hexdigest()


def _hash_our_record(record: dict[str, Any]) -> str:
    """Hash our ChatML record (same as dedup script)."""
    parts: list[str] = []
    for msg in record.get("messages", []):
        role = msg.get("role", "")
        if role == "system":
            continue
        content = msg.get("content", "")
        if isinstance(content, (dict, list)):
            content = json.dumps(content)
        parts.append(f"{role}:{_normalize(content)}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _extract_structured_content_parts(role: str, content: dict[str, Any] | list[Any]) -> list[str]:
    if isinstance(content, dict) and "conversation" in content:
        return [f"{t.get('role', '')}:{_normalize(t.get('content', ''))}" for t in content["conversation"]]
    if isinstance(content, dict) and "instructions" in content:
        return [f"instructions:{_normalize(content['instructions'])}"]
    return [f"{role}:{_normalize(json.dumps(content))}"]


def _extract_messages_parts(msgs: list[dict[str, Any]]) -> list[str]:
    parts: list[str] = []
    for msg in msgs:
        role = msg.get("role", "")
        if role == "system":
            continue
        content = msg.get("content", "")
        if isinstance(content, (dict, list)):
            parts.extend(_extract_structured_content_parts(role, content))
        else:
            parts.append(f"{role}:{_normalize(content)}")
    return parts


def _extract_hetzner_text(record: dict[str, Any]) -> str:
    """Extract conversational text from a HetznerS3 record (any format).

    Returns normalized user+assistant text concatenated for hashing.
    """
    if "messages" in record:
        parts = _extract_messages_parts(record["messages"])
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()

    if "instructions" in record:
        parts = [f"instructions:{_normalize(record['instructions'])}"]
        if record.get("category"):
            parts.append(f"category:{_normalize(record['category'])}")
        return hashlib.sha256("\n".join(parts).encode()).hexdigest()

    parts = [f"{k}:{_normalize(v)}" for k, v in record.items() if isinstance(v, str) and len(v) > MIN_VALUE_CHARS]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _find_hetzner_files() -> list[tuple[str, Path]]:
    """Find all JSONL files in hetzner dir."""
    results: list[tuple[str, Path]] = []
    for root, _dirs, files in os.walk(HETZNER_DIR):
        for fname in sorted(files):
            if not fname.endswith(".jsonl"):
                continue
            fpath = Path(root) / fname
            if fpath.stat().st_size == 0:
                continue
            rel = fpath.relative_to(HETZNER_DIR)
            results.append((str(rel), fpath))
    return results


def _load_our_hashes() -> set[str]:
    our_hashes: set[str] = set()
    with OUR_DEDUPED.open(encoding="utf-8") as f:
        for raw_line in f:
            if line := raw_line.strip():
                our_hashes.add(_hash_our_record(json.loads(line)))
    return our_hashes


def _hash_hetzner_file(rel_path: str, fpath: Path, hetzner_hashes: set[str]) -> int:
    count = 0
    try:
        with fpath.open(encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                hetzner_hashes.add(_extract_hetzner_text(record))
                count += 1
    except Exception as e:
        print(f"  ERROR reading {rel_path}: {e}", file=sys.stderr)
    return count


def _write_overlap_report(
    our_hashes: set[str],
    hetzner_hashes: set[str],
    hetzner_stats: dict[str, dict[str, Any]],
) -> Path:
    overlap = our_hashes & hetzner_hashes
    only_ours = our_hashes - hetzner_hashes
    only_hetzner = hetzner_hashes - our_hashes

    report_path = OUTPUT_DIR / "hetzner_overlap_report.txt"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("HetznerS3 Overlap Report\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Our deduped records:    {len(our_hashes):>10,}\n")
        f.write(f"HetznerS3 unique hashes:  {len(hetzner_hashes):>10,}\n")
        f.write(f"Overlap (in both):       {len(overlap):>10,}\n")
        f.write(f"  % of ours in Hetzner:   {len(overlap) / len(our_hashes) * 100:.1f}%\n")
        f.write(f"Only in ours (new):       {len(only_ours):>10,}\n")
        f.write(f"Only in Hetzner:          {len(only_hetzner):>10,}\n\n")
        f.write("HetznerS3 files processed:\n")
        for rel_path, stats in sorted(hetzner_stats.items()):
            f.write(f"  {rel_path:60s} {stats['records']:>10,} records\n")
    return report_path


def main() -> None:
    print("Loading our deduped records...", file=sys.stderr)
    our_hashes = _load_our_hashes()
    print(f"  Our deduped: {len(our_hashes):,} unique hashes", file=sys.stderr)

    hetzner_files = _find_hetzner_files()
    hetzner_hashes: set[str] = set()
    hetzner_stats: dict[str, dict[str, Any]] = {}

    print(f"\nHashing {len(hetzner_files)} HetznerS3 files...", file=sys.stderr)
    for rel_path, fpath in hetzner_files:
        count = _hash_hetzner_file(rel_path, fpath, hetzner_hashes)
        hetzner_stats[rel_path] = {"records": count}
        print(f"  {rel_path}: {count:,} records", file=sys.stderr)

    print(f"\n  HetznerS3 total: {len(hetzner_hashes):,} unique hashes", file=sys.stderr)

    overlap = our_hashes & hetzner_hashes
    print("\nCross-reference results:")
    print(f"  Our unique:     {len(our_hashes):>10,}")
    print(f"  HetznerS3 unique: {len(hetzner_hashes):>10,}")
    print(f"  Overlap:          {len(overlap):>10,} ({len(overlap) / len(our_hashes) * 100:.1f}% of ours)")
    print(f"  Only in ours:     {len(our_hashes - hetzner_hashes):>10,}")
    print(f"  Only in Hetzner:  {len(hetzner_hashes - our_hashes):>10,}")

    report_path = _write_overlap_report(our_hashes, hetzner_hashes, hetzner_stats)
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
