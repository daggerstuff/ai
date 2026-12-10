#!/usr/bin/env python3
"""
Stage 5 DPO Dataset Ingestion Pipeline

Downloads and formats preference datasets for DPO training:
- mlx-community/Human-Like-DPO
- flammenai/character-roleplay-DPO
- PJMixers/unalignment_toxic-dpo-v0.2

Output: ai/training_data_consolidated/final/MASTER_STAGE_5.jsonl
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from datasets import load_dataset

MIN_MESSAGES = 2


def _first_non_empty(record: dict[str, Any], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        if record.get(key):
            return str(record[key])
    return None


def _extract_from_messages(record: dict[str, Any]) -> tuple[str | None, str | None]:
    prompt: str | None = None
    chosen: str | None = None
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < MIN_MESSAGES:
        return prompt, chosen
    for msg in messages:
        role = msg.get("role")
        if role == "user":
            prompt = msg.get("content", "")
        elif role == "assistant" and not chosen:
            chosen = msg.get("content", "")
    return prompt, chosen


def normalize_schema(record: dict[str, Any]) -> dict[str, str] | None:
    """
    Normalize different dataset schemas to standard format:
    {prompt: str, chosen: str, rejected: str}
    """
    prompt = _first_non_empty(record, ("prompt", "question", "input", "instruction"))
    chosen = _first_non_empty(record, ("chosen", "response_a", "preferred", "accepted", "output"))
    rejected = _first_non_empty(record, ("rejected", "response_b", "dispreferred", "rejected_response"))

    if not prompt:
        msg_prompt, msg_chosen = _extract_from_messages(record)
        prompt = msg_prompt
        if not chosen and msg_chosen:
            chosen = msg_chosen

    if not chosen and "chosen_response" in record:
        chosen = str(record["chosen_response"])

    if not rejected and "rejected_response" in record:
        rejected = str(record["rejected_response"])

    if not prompt or not chosen or not rejected:
        return None

    return {"prompt": prompt, "chosen": chosen, "rejected": rejected}


def validate_record(record: dict[str, str]) -> bool:
    """Validate that all fields are non-empty strings."""
    return all(
        isinstance(record.get(key), str) and len(record[key].strip()) > 0 for key in ["prompt", "chosen", "rejected"]
    )


def compute_hash(record: dict[str, str]) -> str:
    """Compute deterministic hash for deduplication."""
    content = f"{record['prompt']}||{record['chosen']}||{record['rejected']}"
    return hashlib.sha256(content.encode()).hexdigest()


def ingest_dataset(
    dataset_name: str,
    seen_hashes: set,
    output_file: Path,
    stats: dict[str, int],
) -> None:
    """Ingest a single dataset and append to output file."""
    print(f"\n{'=' * 60}")
    print(f"Processing: {dataset_name}")
    print(f"{'=' * 60}")

    try:
        dataset = load_dataset(dataset_name, split="train")
    except Exception as e:
        print(f"ERROR: Failed to load {dataset_name}: {e}")
        stats["failed_datasets"] += 1
        return

    print(f"Loaded {len(dataset)} records")

    processed = 0
    skipped_invalid = 0
    skipped_duplicate = 0

    with output_file.open("a", encoding="utf-8") as f:
        for record in dataset:
            normalized = normalize_schema(record)

            if not normalized:
                skipped_invalid += 1
                continue

            if not validate_record(normalized):
                skipped_invalid += 1
                continue

            record_hash = compute_hash(normalized)
            if record_hash in seen_hashes:
                skipped_duplicate += 1
                continue

            seen_hashes.add(record_hash)
            f.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            processed += 1

            if processed % 1000 == 0:
                print(f"  Processed: {processed:,} records...")

    print(f"✓ Added: {processed:,}")
    print(f"  Skipped (invalid): {skipped_invalid:,}")
    print(f"  Skipped (duplicate): {skipped_duplicate:,}")

    stats["total_records"] += processed
    stats["total_invalid"] += skipped_invalid
    stats["total_duplicate"] += skipped_duplicate


def main():
    """Main ingestion pipeline."""
    print("Stage 5 DPO Dataset Ingestion")
    print("=" * 60)

    # Setup output directory
    output_dir = Path(__file__).parent.parent / "training_data_consolidated" / "final"
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / "MASTER_STAGE_5.jsonl"

    # Clear output file if it exists
    if output_file.exists():
        output_file.unlink()

    # Datasets to ingest
    datasets = [
        "mlx-community/Human-Like-DPO",
        "flammenai/character-roleplay-DPO",
        "Dahoas/rm-static",
    ]

    seen_hashes: set = set()
    stats = {
        "total_records": 0,
        "total_invalid": 0,
        "total_duplicate": 0,
        "failed_datasets": 0,
    }

    for dataset_name in datasets:
        ingest_dataset(dataset_name, seen_hashes, output_file, stats)

    # Print summary
    print(f"\n{'=' * 60}")
    print("INGESTION COMPLETE")
    print(f"{'=' * 60}")
    print(f"Total records: {stats['total_records']:,}")
    print(f"Invalid records: {stats['total_invalid']:,}")
    print(f"Duplicate records: {stats['total_duplicate']:,}")
    print(f"Failed datasets: {stats['failed_datasets']}")
    print(f"\nOutput: {output_file}")

    if stats["total_records"] == 0:
        print("\nWARNING: No records were ingested!")
        sys.exit(1)

    return 0


if __name__ == "__main__":
    sys.exit(main())
