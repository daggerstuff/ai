import contextlib
import csv as csv_module
import glob
import io
import json
import logging
import os
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pipelines.data_processing.extractors.book_extractor import BookExtractor
from pipelines.data_processing.extractors.dataset_loader import DatasetLoader
from pipelines.data_processing.extractors.s3_streamer import S3Streamer
from pipelines.data_processing.processors.chatml_converter import ChatMLConverter
from pipelines.data_processing.processors.quality_filter import QualityFilter
from pipelines.data_processing.processors.safety_processors import HackathonSafetyProcessor

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[4]

GDRIVE_REMOTES = ["gdrive:", "drive:"]


def categorize_file(filepath: str) -> str:
    lower_f = filepath.lower()
    if "voice" in lower_f or "transcript" in lower_f or "podcast" in lower_f or "youtube" in lower_f:
        return "voice_training"
    if "reasoning" in lower_f or "cot" in lower_f or "sharegpt" in lower_f:
        return "reasoning_enhancement"
    if "persona" in lower_f or "character" in lower_f or "roleplay" in lower_f:
        return "personality_balancing"
    if lower_f.endswith((".pdf", ".epub")):
        return "psychology_knowledge"
    return "mental_health_conversations"


_DEV_PATTERNS = (
    "node_modules",
    ".git",
    ".local/share/pnpm",
    ".npm/",
    "site-packages",
    ".dist-info",
    "__pycache__",
    "distro-info",
    "/backups/coder",
)

_BINARY_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".mp4",
    ".mp3",
    ".wav",
    ".zip",
    ".tar",
    ".gz",
    ".whl",
    ".bin",
    ".exe",
    ".so",
    ".dll",
    ".pyc",
    ".lock",
    ".crt",
    ".key",
    ".pem",
    ".md",
    ".txt",
    ".rst",
    ".html",
    ".htm",
    ".js",
    ".ts",
    ".css",
    ".scss",
    ".yaml",
    ".yml",
    ".toml",
    ".ini",
    ".cfg",
    ".sh",
    ".bash",
    ".env",
    ".log",
    ".xml",
    ".svg",
    ".ico",
)

_JUNK_NAMES = (
    "log.jsonl",
    "events.jsonl",
    "history.jsonl",
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "dataset_info.json",
    "hyperparameters.json",
    "training_config.json",
    "acquisition_summary.json",
    "icecraw-aws.csv",
    "clinical_scores.csv",  # score metadata, not training data
    "_test_report.json",
    "conversation_metadata.csv",
)


def _is_ignored_path(lower_f: str) -> bool:
    return (
        "_processed" in lower_f
        or (lower_f.startswith("archive/gdrive/") and "chad_drive_imported" not in lower_f)
        or lower_f.startswith("archive/vps_archaeology/")
        or lower_f.split("/", maxsplit=1)[0] == "test"
    )


def should_skip(filepath: str) -> bool:
    lower_f = filepath.lower()
    fname = lower_f.split("/")[-1]
    if any(p in lower_f for p in _DEV_PATTERNS):
        return True
    if any(lower_f.endswith(ext) for ext in _BINARY_EXTS):
        return True
    if any(fname == j or fname.endswith(j) for j in _JUNK_NAMES):
        return True
    return _is_ignored_path(lower_f)


def _wrap_json_payload(data: Any, category: str, file_key: str) -> Iterator[dict[str, Any]]:
    if isinstance(data, list):
        for item in data:
            yield {"raw_data": item, "metadata": {"source_family": category, "file_key": file_key}}
    elif isinstance(data, dict):
        yield {"raw_data": data, "metadata": {"source_family": category, "file_key": file_key}}


def _extract_book_chunks(
    temp_path: str, lower_path: str, file_key: str, book_ext: Any
) -> Iterator[dict[str, Any]]:
    chunks = book_ext.extract_epub(temp_path) if lower_path.endswith(".epub") else book_ext.extract_pdf(temp_path)
    for chunk in chunks:
        yield {
            "raw_data": {"text": chunk},
            "metadata": {"source_family": "psychology_knowledge", "file_key": file_key},
        }


def _stream_local_jsonl(filepath: str, category: str) -> Iterator[dict[str, Any]]:
    with open(filepath, encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            if line := raw_line.strip():
                with contextlib.suppress(Exception):
                    yield {
                        "raw_data": json.loads(line),
                        "metadata": {"source_family": category, "file_key": filepath},
                    }


def _stream_local_json(filepath: str, category: str) -> Iterator[dict[str, Any]]:
    with contextlib.suppress(Exception), open(filepath, encoding="utf-8", errors="replace") as f:
        yield from _wrap_json_payload(json.load(f), category, filepath)


def _stream_local_csv(filepath: str, category: str) -> Iterator[dict[str, Any]]:
    with contextlib.suppress(Exception), open(filepath, encoding="utf-8", errors="replace") as f:
        for row in csv_module.DictReader(f):
            yield {"raw_data": row, "metadata": {"source_family": category, "file_key": filepath}}


def stream_local_file(filepath: str, book_ext: Any) -> Iterator[dict[str, Any]]:
    lower_f = filepath.lower()
    category = categorize_file(filepath)

    if lower_f.endswith(".jsonl"):
        yield from _stream_local_jsonl(filepath, category)
    elif lower_f.endswith(".json"):
        yield from _stream_local_json(filepath, category)
    elif lower_f.endswith(".csv"):
        yield from _stream_local_csv(filepath, category)
    elif lower_f.endswith((".epub", ".pdf")):
        with contextlib.suppress(Exception):
            yield from _extract_book_chunks(filepath, lower_f, filepath, book_ext)


def _stream_s3_book(
    streamer: Any, f: str, lower_f: str, book_ext: Any
) -> Iterator[dict[str, Any]]:
    tmp_dir = "/dev/shm" if os.path.exists("/dev/shm") else "/tmp"
    temp_path = os.path.join(tmp_dir, os.path.basename(f))
    streamer.download_to_file(f, temp_path)
    try:
        yield from _extract_book_chunks(temp_path, lower_f, f, book_ext)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def stream_s3_records(streamer: Any, data_ext: Any, book_ext: Any) -> Iterator[dict[str, Any]]:
    for f in list(streamer.list_files("")):
        if should_skip(f):
            continue
        lower_f = f.lower()
        category = categorize_file(f)

        with contextlib.suppress(Exception):
            if lower_f.endswith((".jsonl", ".json")):
                yield from data_ext.load_jsonl(f, category, category)
            elif lower_f.endswith(".csv"):
                yield from data_ext.load_csv(f, category, category)
            elif lower_f.endswith((".epub", ".pdf")):
                yield from _stream_s3_book(streamer, f, lower_f, book_ext)


def _rclone_cat(full_path: str) -> bytes:
    result = subprocess.run(["rclone", "cat", full_path], capture_output=True, timeout=120, check=False)
    return result.stdout


def _stream_gdrive_file(
    full_path: str, path: str, lower_path: str, category: str, book_ext: Any
) -> Iterator[dict[str, Any]]:
    if lower_path.endswith(".jsonl"):
        for raw_line in _rclone_cat(full_path).split(b"\n"):
            if line := raw_line.strip():
                with contextlib.suppress(Exception):
                    yield {
                        "raw_data": json.loads(line),
                        "metadata": {"source_family": category, "file_key": full_path},
                    }
    elif lower_path.endswith(".json"):
        with contextlib.suppress(Exception):
            yield from _wrap_json_payload(json.loads(_rclone_cat(full_path)), category, full_path)
    elif lower_path.endswith(".csv"):
        reader = csv_module.DictReader(io.StringIO(_rclone_cat(full_path).decode("utf-8", errors="replace")))
        for row in reader:
            yield {"raw_data": row, "metadata": {"source_family": category, "file_key": full_path}}
    elif lower_path.endswith((".epub", ".pdf")):
        tmp_dir = "/dev/shm" if os.path.exists("/dev/shm") else "/tmp"
        temp_path = os.path.join(tmp_dir, os.path.basename(path))
        subprocess.run(["rclone", "copy", full_path, tmp_dir], timeout=120, check=False)
        try:
            yield from _extract_book_chunks(temp_path, lower_path, full_path, book_ext)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


def _stream_gdrive_remote(remote: str, book_ext: Any) -> Iterator[dict[str, Any]]:
    result = subprocess.run(
        ["rclone", "lsjson", "--recursive", "--files-only", remote],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    if result.returncode != 0:
        return
    for file_info in json.loads(result.stdout):
        path = file_info["Path"]
        lower_path = path.lower()
        if should_skip(lower_path) or not lower_path.endswith((".jsonl", ".json", ".csv", ".pdf", ".epub")):
            continue
        with contextlib.suppress(Exception):
            yield from _stream_gdrive_file(f"{remote}{path}", path, lower_path, categorize_file(path), book_ext)


def stream_gdrive_records(book_ext):
    """Scans both gdrive remotes directly via rclone lsjson and streams file contents."""
    for remote in GDRIVE_REMOTES:
        with contextlib.suppress(Exception):
            yield from _stream_gdrive_remote(remote, book_ext)


def stream_local_records(book_ext):
    local_files = glob.glob(str(_PROJECT_ROOT / "ai" / "data" / "**" / "*"), recursive=True)

    for f in local_files:
        if not os.path.isfile(f):
            continue
        if should_skip(f):
            continue
        yield from stream_local_file(f, book_ext)


def all_records(streamer, data_ext, book_ext):
    yield from stream_s3_records(streamer, data_ext, book_ext)
    yield from stream_gdrive_records(book_ext)
    yield from stream_local_records(book_ext)


SHARD_SIZE = 50_000
OUTPUT_PREFIX = "final_dataset/v5_shards"
CHECKPOINT_KEY = "final_dataset/v5_checkpoint.json"


def load_checkpoint(streamer):
    """Load the set of already-processed file keys from S3."""
    try:
        response = streamer.client.get_object(Bucket=streamer.bucket, Key=CHECKPOINT_KEY)
        data = json.loads(response["Body"].read())
        done = set(data.get("completed_files", []))
        shard_num = data.get("next_shard", 0)
        return done, shard_num
    except Exception:
        return set(), 0


def save_checkpoint(streamer, completed_files, next_shard):
    """Save checkpoint to S3."""
    data = json.dumps({"completed_files": list(completed_files), "next_shard": next_shard}).encode("utf-8")
    streamer.client.put_object(Bucket=streamer.bucket, Key=CHECKPOINT_KEY, Body=data)


def upload_shard(streamer, shard_records, shard_num, prefix=OUTPUT_PREFIX):
    """Upload a completed shard to S3."""
    key = f"{prefix}/shard_{shard_num:05d}.jsonl"
    body = "\n".join(json.dumps(r) for r in shard_records).encode("utf-8")
    streamer.client.put_object(Bucket=streamer.bucket, Key=key, Body=body)
    return key


@dataclass
class _ExtractionState:
    streamer: S3Streamer
    completed_files: set[Any]
    shard_num: int
    converter: ChatMLConverter = field(default_factory=ChatMLConverter)
    quality: QualityFilter = field(default_factory=QualityFilter)
    safety: HackathonSafetyProcessor = field(default_factory=HackathonSafetyProcessor)
    total_raw: int = 0
    total_valid: int = 0
    total_routed_toxic: int = 0
    current_shard: list[Any] = field(default_factory=list)
    toxic_review_shard: list[Any] = field(default_factory=list)

    def _flush_if_full(self, shard: list[Any], prefix: str = OUTPUT_PREFIX) -> list[Any]:
        if len(shard) < SHARD_SIZE:
            return shard
        upload_shard(self.streamer, shard, self.shard_num, prefix=prefix)
        self.shard_num += 1
        save_checkpoint(self.streamer, self.completed_files, self.shard_num)
        return []

    def process_source(self, source_generator, source_label: str) -> None:
        del source_label
        for raw_record in source_generator:
            file_key = raw_record.get("metadata", {}).get("file_key", "")
            if file_key in self.completed_files:
                continue
            self.total_raw += 1
            try:
                chatml = self.converter.convert(raw_record)
                safety_result = self.safety.process(chatml)
                chatml = safety_result.cleaned_record

                if safety_result.report.routed_to_toxic_review:
                    self.total_routed_toxic += 1
                    self.toxic_review_shard.append(chatml)
                    self.toxic_review_shard = self._flush_if_full(
                        self.toxic_review_shard, prefix="final_dataset/v5_toxic_review"
                    )
                    continue

                if self.quality.passes_filter(chatml):
                    self.total_valid += 1
                    self.current_shard.append(chatml)
                    self.current_shard = self._flush_if_full(self.current_shard)
            except Exception as exc:
                logger.warning("Record processing failed: %s", exc)

    def finalize(self) -> None:
        if self.current_shard:
            upload_shard(self.streamer, self.current_shard, self.shard_num)
            self.shard_num += 1
        if self.toxic_review_shard:
            upload_shard(self.streamer, self.toxic_review_shard, self.shard_num, prefix="final_dataset/v5_toxic_review")
            self.shard_num += 1
        save_checkpoint(self.streamer, self.completed_files, self.shard_num)


def main():
    streamer = S3Streamer()
    DatasetLoader(streamer)
    book_ext = BookExtractor(streamer)
    completed_files, next_shard = load_checkpoint(streamer)
    state = _ExtractionState(streamer=streamer, completed_files=completed_files, shard_num=next_shard)

    # Phase 1: Google Drive (both accounts) — S3 was already extracted
    state.process_source(stream_gdrive_records(book_ext), "GDrive")
    # Phase 2: Local ai/data
    state.process_source(stream_local_records(book_ext), "Local")
    state.finalize()

    print(
        f"Pipeline complete: {state.total_raw} raw, {state.total_valid} valid, {state.total_routed_toxic} toxic review"
    )


if __name__ == "__main__":
    main()
