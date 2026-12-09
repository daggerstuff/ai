"""
PIX-4240 standalone safety pass driver.

Runs the HackathonSafetyProcessor over local hackathon-sourced records
(ChatML-formatted JSONL or raw extracts) and produces:

  <out_dir>/clear/shard_NNNNN.jsonl    — PII-stripped, no-routed-toxic
  <out_dir>/toxic_review/shard_NNNNN.jsonl — records routed for human review
  <out_dir>/reports/safety_report.json — aggregate counts + sample findings

The script is deterministic, side-effect-free outside --out-dir, and uses no
network or ML model. It's safe to run against a checkout of hackathon data
without modifying the main extract_everything.py pipeline.

Usage from ai/ repo root:

  python -m dataset_pipeline.scripts.run_safety_pass \
      --input-dir /path/to/hackathon/data \
      --out-dir /tmp/pix-4240-safety-out

  python -m dataset_pipeline.scripts.run_safety_pass \
      --input-file /path/to/single.jsonl \
      --out-dir /tmp/pix-4240-safety-out
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipelines.data_processing.processors.chatml_converter import ChatMLConverter
from pipelines.data_processing.processors.safety_processors import (
    HackathonSafetyProcessor,
    SafetyReport,
)

# Shard size matches extract_everything.py's SHARD_SIZE for consistency
MIN_SAMPLE_FINDINGS = 50


SHARD_SIZE = 50000

logger = logging.getLogger(__name__)

# Maximum number of per-error detail lines to log before switching to a summary
# count, so a bad input file does not flood the log.
_MAX_LOGGED_ERRORS = 50


def _iter_jsonl_records(input_path: Path) -> Iterator[dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield _normalize(raw, input_path)


def _iter_json_records(input_path: Path) -> Iterator[dict[str, Any]]:
    with input_path.open("r", encoding="utf-8") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError:
            return
    if isinstance(data, list):
        for item in data:
            yield _normalize(item, input_path)
    elif isinstance(data, dict):
        yield _normalize(data, input_path)


def _iter_csv_records(input_path: Path) -> Iterator[dict[str, Any]]:
    with input_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            yield {
                "raw_data": dict(row),
                "metadata": {
                    "source_family": "mental_health_conversations",
                    "file_key": str(input_path),
                },
            }


_RECORD_ITERATORS = {
    ".jsonl": _iter_jsonl_records,
    ".json": _iter_json_records,
    ".csv": _iter_csv_records,
}


def iter_raw_records(input_path: Path) -> Iterator[dict[str, Any]]:
    """
    Yield raw records from a path. Accepts:
      - *.jsonl : one JSON object per line (raw or ChatML)
      - *.json  : a single JSON list/object
      - *.csv   : rows (treated as dict-shaped records)
      - a directory containing any of the above (recursive)
    """
    if input_path.is_dir():
        for child in sorted(input_path.rglob("*")):
            if child.is_file() and child.suffix.lower() in _RECORD_ITERATORS:
                yield from iter_raw_records(child)
        return

    if reader := _RECORD_ITERATORS.get(input_path.suffix.lower()):
        yield from reader(input_path)


def _normalize(raw: Any, source: Path) -> dict[str, Any]:
    """
    Normalize a raw JSON object to the shape extract_everything.py expects:
    {"raw_data": ..., "metadata": {...}}. If it's already a ChatML record
    (has "messages" key), wrap it so the safety processor can consume either.
    """
    if isinstance(raw, dict) and "messages" in raw:
        existing_meta = raw.get("metadata", {})
        meta = {"source_family": "mental_health_conversations", "file_key": str(source)}
        if isinstance(existing_meta, dict):
            meta.update({k: v for k, v in existing_meta.items() if k not in meta})
        return {
            "raw_data": raw,
            "metadata": meta,
        }
    if isinstance(raw, dict) and "raw_data" in raw:
        return raw
    return {
        "raw_data": raw if isinstance(raw, dict) else {"text": str(raw)},
        "metadata": {
            "source_family": "mental_health_conversations",
            "file_key": str(source),
        },
    }


def _prepare_output_dirs(out_dir: Path) -> tuple[Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    clear_dir = out_dir / "clear"
    toxic_dir = out_dir / "toxic_review"
    report_dir = out_dir / "reports"
    # Clean stale shards from previous runs to prevent contamination
    for d in (clear_dir, toxic_dir, report_dir):
        if d.exists():
            for f in d.glob("shard_*.jsonl"):
                f.unlink()
            for f in d.glob("*.json"):
                f.unlink()
    clear_dir.mkdir(exist_ok=True)
    toxic_dir.mkdir(exist_ok=True)
    report_dir.mkdir(exist_ok=True)
    return clear_dir, toxic_dir, report_dir


def _flush_shard(records: list[dict[str, Any]], shard_dir: Path, idx: int) -> int:
    if not records:
        return idx
    path = shard_dir / f"shard_{idx:05d}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    records.clear()
    return idx + 1


@dataclass
class _SafetyPassState:
    clear_dir: Path
    toxic_dir: Path
    shard_size: int
    processor: HackathonSafetyProcessor = field(default_factory=HackathonSafetyProcessor)
    converter: ChatMLConverter = field(default_factory=ChatMLConverter)
    total_raw: int = 0
    total_clear: int = 0
    total_toxic: int = 0
    total_pii_findings: int = 0
    pii_by_type: dict[str, int] = field(default_factory=dict)
    tox_by_category: dict[str, int] = field(default_factory=dict)
    clinical_match_count: int = 0
    sample_toxic_findings: list[dict[str, Any]] = field(default_factory=list)
    dropped_convert: int = 0
    dropped_process: int = 0
    logged_errors: int = 0
    clear_shard: list[dict[str, Any]] = field(default_factory=list)
    toxic_shard: list[dict[str, Any]] = field(default_factory=list)
    clear_idx: int = 0
    toxic_idx: int = 0

    def _log_drop(self, stage: str, exc: Exception) -> None:
        if self.logged_errors < _MAX_LOGGED_ERRORS:
            logger.warning("dropping record %d: %s: %s", self.total_raw, stage, exc)
            self.logged_errors += 1

    def _record_stats(self, report: SafetyReport) -> None:
        for pii_type, count in report.pii_counts.items():
            self.pii_by_type[pii_type] = self.pii_by_type.get(pii_type, 0) + count
            self.total_pii_findings += count

        for cat in report.toxicity_triggered_categories:
            self.tox_by_category[cat] = self.tox_by_category.get(cat, 0) + 1
        self.clinical_match_count += len(report.clinical_matches_summary)

        if len(self.sample_toxic_findings) < MIN_SAMPLE_FINDINGS and report.toxicity_findings_summary:
            remaining = MIN_SAMPLE_FINDINGS - len(self.sample_toxic_findings)
            self.sample_toxic_findings.extend(report.toxicity_findings_summary[: min(3, remaining)])

    def process_record(self, raw_record: dict[str, Any]) -> None:
        self.total_raw += 1
        try:
            chatml = self.converter.convert(raw_record)
        except Exception as exc:
            self.dropped_convert += 1
            self._log_drop("ChatML conversion failed", exc)
            return

        try:
            result = self.processor.process(chatml)
        except Exception as exc:
            self.dropped_process += 1
            self._log_drop("safety processing failed", exc)
            return

        report: SafetyReport = result.report
        cleaned = result.cleaned_record
        self._record_stats(report)

        if report.routed_to_toxic_review:
            self.total_toxic += 1
            self.toxic_shard.append(cleaned)
            if len(self.toxic_shard) >= self.shard_size:
                self.toxic_idx = _flush_shard(self.toxic_shard, self.toxic_dir, self.toxic_idx)
        else:
            self.total_clear += 1
            self.clear_shard.append(cleaned)
            if len(self.clear_shard) >= self.shard_size:
                self.clear_idx = _flush_shard(self.clear_shard, self.clear_dir, self.clear_idx)

    def flush_all(self) -> None:
        self.clear_idx = _flush_shard(self.clear_shard, self.clear_dir, self.clear_idx)
        self.toxic_idx = _flush_shard(self.toxic_shard, self.toxic_dir, self.toxic_idx)

    def build_aggregate(self, input_path: Path, out_dir: Path) -> dict[str, Any]:
        return {
            "input_path": str(input_path),
            "out_dir": str(out_dir),
            "totals": {
                "raw_records": self.total_raw,
                "clear_records": self.total_clear,
                "routed_toxic_review": self.total_toxic,
                "dropped_convert_errors": self.dropped_convert,
                "dropped_process_errors": self.dropped_process,
            },
            "pii": {
                "total_findings": self.total_pii_findings,
                "by_type": self.pii_by_type,
            },
            "toxicity": {
                "by_category": self.tox_by_category,
                "clinical_matches_downgraded": self.clinical_match_count,
                "sample_findings": self.sample_toxic_findings,
            },
        }


def run_pass(input_path: Path, out_dir: Path, shard_size: int = SHARD_SIZE) -> dict[str, Any]:
    """
    Execute the safety pass over input. Returns the aggregate report dict.
    """
    clear_dir, toxic_dir, report_dir = _prepare_output_dirs(out_dir)
    state = _SafetyPassState(clear_dir=clear_dir, toxic_dir=toxic_dir, shard_size=shard_size)

    for raw_record in iter_raw_records(input_path):
        state.process_record(raw_record)

    state.flush_all()
    aggregate = state.build_aggregate(input_path, out_dir)

    report_path = report_dir / "safety_report.json"
    with report_path.open("w", encoding="utf-8") as fh:
        json.dump(aggregate, fh, indent=2, ensure_ascii=False)
    return aggregate


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PIX-4240 heuristic toxicity + PII stripping safety pass for hackathon data.",
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--input-dir", type=Path, help="Directory of hackathon data.")
    group.add_argument("--input-file", type=Path, help="Single hackathon file (.jsonl/.json/.csv).")
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory (clear/, toxic_review/, reports/ subdirs created).",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=SHARD_SIZE,
        help=f"Records per output shard (default {SHARD_SIZE}).",
    )
    args = parser.parse_args()

    if args.shard_size <= 0:
        parser.error("--shard-size must be a positive integer")

    input_path: Path = args.input_dir or args.input_file
    if not input_path.exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        return 2

    report = run_pass(input_path, args.out_dir, shard_size=args.shard_size)
    if report["totals"]["raw_records"] == 0:
        print("ERROR: No records found in input", file=sys.stderr)
        return 1
    print(json.dumps(report["totals"], indent=2))
    print(f"PII findings: {report['pii']['total_findings']}")
    print(f"Toxicity by category: {report['toxicity']['by_category']}")
    print(f"Report written to: {args.out_dir / 'reports' / 'safety_report.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
