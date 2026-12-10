"""Flexible adapter for extracting data from arbitrary GitHub repositories.

Designed for PIX-4239: extracts raw CSV/JSON/JSONL data from GitHub repos
identified in the hackathon research map (PIX-4238) and converts them to
standardized ChatML format.

Supports common mental health hackathon data patterns:
  - CSV with text/label columns (classification datasets)
  - JSON conversation arrays with speaker/utterance turns
  - ShareGPT-format conversations
  - JSONL with pre-formatted message arrays
  - Generic text/label pair CSVs

The adapter uses the GitHub API (`gh api`) to browse repo trees and
`raw.githubusercontent.com` for file downloads, avoiding full clones for
repos under ~50 MB.

Output records conform to the standardized ChatML schema defined in
base_adapter.py.
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai.pipelines.data_processing.dataset_adapters.adapter_factory import register_adapter
from ai.pipelines.data_processing.dataset_adapters.base_adapter import BaseDatasetAdapter

# File extensions we consider as potential data files
MIN_TURNS = 2
INFORMAL_TEXT_MAX_CHARS = 280


_DATA_EXTENSIONS = {".csv", ".json", ".jsonl", ".tsv"}

# Directories to skip when scanning repo trees
_SKIP_DIRS = {
    ".git",
    ".github",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".idea",
    ".vscode",
    "dist",
    "build",
}

# Max file size to download (50 MB) — larger files should use git clone
_MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

# Common column name patterns for mental health datasets
_TEXT_COLUMN_CANDIDATES = [
    "text",
    "content",
    "body",
    "post",
    "message",
    "utterance",
    "statement",
    "tweet",
    "comment",
    "response",
    "answer",
    "input",
    "prompt",
    "seeker",
    "user",
    "patient",
    "client",
]

_LABEL_COLUMN_CANDIDATES = [
    "label",
    "category",
    "class",
    "target",
    "diagnosis",
    "disorder",
    "condition",
    "sentiment",
    "emotion",
    "mental_state",
    "mental_health",
    "status",
    "flag",
]

_ASSISTANT_COLUMN_CANDIDATES = [
    "response",
    "answer",
    "reply",
    "supporter",
    "therapist",
    "assistant",
    "counselor",
    "output",
    "target",
    "completion",
]

# Speaker role mappings for conversation data
_SPEAKER_USER_VALUES = {
    "seeker",
    "user",
    "client",
    "patient",
    "human",
    "speaker_a",
    "speaker1",
    "person",
    "speaker",
}

_SPEAKER_ASSISTANT_VALUES = {
    "supporter",
    "therapist",
    "assistant",
    "counselor",
    "gpt",
    "system",
    "agent",
    "speaker_b",
    "speaker2",
    "bot",
}


_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _gh_api(args: list[str]) -> str:
    """Run a gh api command and return stdout. Raises on failure."""
    env = {**os.environ, "NO_COLOR": "1"}
    result = subprocess.run(
        ["gh", "api", *args],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    return _ANSI_RE.sub("", result.stdout)


def _gh_api_json(args: list[str]) -> Any:
    """Run a gh api command and parse JSON output."""
    return json.loads(_gh_api(args))


def _raw_download_url(owner: str, repo: str, branch: str, path: str) -> str:
    """Construct a raw.githubusercontent.com download URL."""
    return f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{path}"


def _should_skip_path(path: str) -> bool:
    """Check if a file path should be skipped (in a skip directory)."""
    parts = Path(path).parts
    return any(part in _SKIP_DIRS for part in parts)


def _is_data_file(path: str) -> bool:
    """Check if a file path has a data file extension."""
    return Path(path).suffix.lower() in _DATA_EXTENSIONS


def _find_column(headers: list[str], candidates: list[str]) -> str | None:
    """Find a column name from candidates, case-insensitive."""
    lower_headers = {h.lower(): h for h in headers}
    for candidate in candidates:
        if candidate in lower_headers:
            return lower_headers[candidate]
    # Partial match
    for candidate in candidates:
        for h in headers:
            if candidate in h.lower():
                return h
    return None


def _classify_csv(
    csv_path: Path,
) -> tuple[list[dict[str, Any]], str]:
    """Parse a CSV and classify its structure.

    Returns (rows, classification) where classification is one of:
      - "text_label"  : single text column + label column
      - "conversation" : user_column + assistant_column
      - "unknown"      : no recognized columns
    """
    with open(csv_path, encoding="utf-8", errors="replace") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return [], "unknown"
        headers = list(reader.fieldnames)
        rows = list(reader)

    # Check for conversation pattern: user + assistant columns
    user_col = _find_column(headers, _TEXT_COLUMN_CANDIDATES)
    assistant_col = _find_column(headers, _ASSISTANT_COLUMN_CANDIDATES)

    if user_col and assistant_col and user_col != assistant_col:
        return rows, "conversation"

    # Check for text + label pattern
    text_col = _find_column(headers, _TEXT_COLUMN_CANDIDATES)
    label_col = _find_column(headers, _LABEL_COLUMN_CANDIDATES)

    if text_col and label_col and text_col != label_col:
        return rows, "text_label"

    if text_col:
        # At least we have a text column — treat label as None
        return rows, "text_label"

    return rows, "unknown"


def _csv_to_chatml_records(
    rows: list[dict[str, Any]],
    source_name: str,
    provenance_fn: Any,
) -> list[dict[str, Any]]:
    """Convert CSV rows to ChatML records, handling both classification and conversation patterns."""
    records: list[dict[str, Any]] = []

    if not rows:
        return records

    headers = list(rows[0].keys())
    user_col = _find_column(headers, _TEXT_COLUMN_CANDIDATES)
    assistant_col = _find_column(headers, _ASSISTANT_COLUMN_CANDIDATES)
    label_col = _find_column(headers, _LABEL_COLUMN_CANDIDATES)

    # Conversation pattern
    if user_col and assistant_col and user_col != assistant_col:
        for row in rows:
            user_text = (row.get(user_col) or "").strip()
            assistant_text = (row.get(assistant_col) or "").strip()
            if not user_text or not assistant_text:
                continue
            messages = [
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ]
            record: dict[str, Any] = {
                "messages": messages,
                "source": source_name,
                "task_type": "therapy_response_generation",
                "diagnostic_tag": (row.get(label_col) or None) if label_col else None,
                "demographic_tags": [],
                "linguistic_style": "mixed",
                "clinical_reviewed": False,
                "provenance": provenance_fn(),
            }
            records.append(record)
        return records

    # Classification pattern (text + label -> symptom_classification)
    if user_col:
        for row in rows:
            text = (row.get(user_col) or "").strip()
            if not text:
                continue
            label = (row.get(label_col) or "").strip() if label_col else ""

            messages = [
                {
                    "role": "user",
                    "content": text,
                },
                {
                    "role": "assistant",
                    "content": f"[{label}] Classification: {text[:200]}..." if label else text[:200],
                },
            ]
            record = {
                "messages": messages,
                "source": source_name,
                "task_type": "symptom_classification" if label else "therapy_response_generation",
                "diagnostic_tag": label or None,
                "demographic_tags": [],
                "linguistic_style": "informal" if len(text) < INFORMAL_TEXT_MAX_CHARS else "mixed",
                "clinical_reviewed": False,
                "provenance": provenance_fn(),
            }
            records.append(record)
        return records

    return records


def _normalize_json_items(data: Any) -> list[Any]:
    if isinstance(data, dict):
        if (
            "data" in data
            and isinstance(data["data"], list)
            and not any(k in data for k in ("dialog", "turns", "conversation", "messages"))
        ):
            return data["data"]
        return [data]
    if isinstance(data, list):
        return data
    return []


def _is_valid_chatml_messages(messages: Any) -> bool:
    if not isinstance(messages, list) or len(messages) < MIN_TURNS:
        return False
    for msg in messages:
        if not isinstance(msg, dict):
            return False
        role = msg.get("role")
        content = msg.get("content")
        if role not in ("system", "user", "assistant") or not isinstance(content, str) or not content.strip():
            return False
    roles = {m["role"] for m in messages}
    return "user" in roles and "assistant" in roles


def _extract_preformatted_chatml(
    item: dict[str, Any],
    source_name: str,
    provenance_fn: Any,
) -> dict[str, Any] | None:
    messages = item.get("messages")
    if not _is_valid_chatml_messages(messages):
        return None
    return {
        "messages": messages,
        "source": source_name,
        "task_type": item.get("task_type", "therapy_response_generation"),
        "diagnostic_tag": item.get("diagnostic_tag"),
        "demographic_tags": item.get("demographic_tags", []),
        "linguistic_style": item.get("linguistic_style", "mixed"),
        "clinical_reviewed": False,
        "provenance": provenance_fn(),
    }


def _resolve_turn_role(
    speaker: str,
    has_user: bool,
    has_assistant: bool,
    chatml_messages: list[dict[str, str]],
) -> str:
    if speaker in _SPEAKER_USER_VALUES:
        return "user"
    if speaker in _SPEAKER_ASSISTANT_VALUES:
        return "assistant"
    if not has_user:
        return "user"
    if not has_assistant:
        return "assistant"
    return "assistant" if chatml_messages[-1]["role"] == "user" else "user"


def _extract_dialog_turns(
    item: dict[str, Any],
    source_name: str,
    provenance_fn: Any,
) -> dict[str, Any] | None:
    turns = item.get("dialog") or item.get("turns") or item.get("conversation") or []
    if not isinstance(turns, list) or len(turns) < MIN_TURNS:
        return None

    chatml_messages: list[dict[str, str]] = []
    situation = item.get("situation") or item.get("context") or ""
    if situation:
        chatml_messages.append({"role": "system", "content": str(situation)})

    has_user = False
    has_assistant = False
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("speaker") or turn.get("from") or turn.get("role") or "").lower()
        utterance = str(
            turn.get("utterance") or turn.get("value") or turn.get("text") or turn.get("content") or ""
        ).strip()
        if not utterance:
            continue
        role = _resolve_turn_role(speaker, has_user, has_assistant, chatml_messages)
        chatml_messages.append({"role": role, "content": utterance})
        has_user = has_user or role == "user"
        has_assistant = has_assistant or role == "assistant"

    if not (has_user and has_assistant and len(chatml_messages) >= MIN_TURNS):
        return None

    return {
        "messages": chatml_messages,
        "source": source_name,
        "task_type": "therapy_response_generation",
        "diagnostic_tag": item.get("emotion_type") or item.get("problem_type"),
        "demographic_tags": [],
        "linguistic_style": "mixed",
        "clinical_reviewed": False,
        "provenance": provenance_fn(),
    }


def _extract_sharegpt(
    item: dict[str, Any],
    source_name: str,
    provenance_fn: Any,
) -> dict[str, Any] | None:
    conversations = item.get("conversations") or []
    if not isinstance(conversations, list) or len(conversations) < MIN_TURNS:
        return None

    chatml_messages: list[dict[str, str]] = []
    has_user = False
    has_assistant = False
    for turn in conversations:
        if not isinstance(turn, dict):
            continue
        speaker = str(turn.get("from", "")).lower()
        value = (turn.get("value") or "").strip()
        if not value:
            continue
        role = "user" if speaker in ("human", "user") else "assistant"
        chatml_messages.append({"role": role, "content": value})
        has_user = has_user or role == "user"
        has_assistant = has_assistant or role == "assistant"

    if not (has_user and has_assistant and len(chatml_messages) >= MIN_TURNS):
        return None

    return {
        "messages": chatml_messages,
        "source": source_name,
        "task_type": "therapy_response_generation",
        "diagnostic_tag": None,
        "demographic_tags": [],
        "linguistic_style": "mixed",
        "clinical_reviewed": False,
        "provenance": provenance_fn(),
    }


def _extract_text_label(
    item: dict[str, Any],
    source_name: str,
    provenance_fn: Any,
) -> dict[str, Any] | None:
    text = str(item.get("text") or item.get("content") or item.get("body") or "").strip()
    label = str(item.get("label") or item.get("category") or item.get("class") or "").strip()
    if not (text and label):
        return None
    return {
        "messages": [
            {"role": "user", "content": text},
            {"role": "assistant", "content": f"[{label}] Classification."},
        ],
        "source": source_name,
        "task_type": "symptom_classification",
        "diagnostic_tag": label,
        "demographic_tags": [],
        "linguistic_style": "informal" if len(text) < INFORMAL_TEXT_MAX_CHARS else "mixed",
        "clinical_reviewed": False,
        "provenance": provenance_fn(),
    }


_JSON_PATTERN_EXTRACTORS = (
    _extract_preformatted_chatml,
    _extract_dialog_turns,
    _extract_sharegpt,
    _extract_text_label,
)


def _json_to_chatml_records(
    data: Any,
    source_name: str,
    provenance_fn: Any,
) -> list[dict[str, Any]]:
    """Convert JSON data to ChatML records, auto-detecting structure."""
    records: list[dict[str, Any]] = []
    for item in _normalize_json_items(data):
        if not isinstance(item, dict):
            continue
        for extractor in _JSON_PATTERN_EXTRACTORS:
            if (record := extractor(item, source_name, provenance_fn)) is not None:
                records.append(record)
                break
    return records


@dataclass(frozen=True)
class RepoSpec:
    """GitHub repository coordinates for GitHubRepoAdapter."""

    full_name: str = ""
    branch: str = ""
    license_name: str = ""
    matched_categories: tuple[str, ...] = ()


@register_adapter("github_repo")
class GitHubRepoAdapter(BaseDatasetAdapter):
    """Flexible adapter for extracting data from arbitrary GitHub repos.

    Unlike dataset-specific adapters, this one discovers data files at
    runtime by browsing the repo tree via the GitHub API. It auto-detects
    CSV and JSON formats and converts them to ChatML.

    Usage:
        adapter = GitHubRepoAdapter(
            "github_repo",
            output_dir,
            repo=RepoSpec(full_name="Karan-g-2003/deep-mental-health-voice"),
        )
        adapter.run()
    """

    def __init__(
        self,
        dataset_name: str,
        output_dir: str | Path,
        *,
        repo: RepoSpec | None = None,
    ) -> None:
        super().__init__(dataset_name, output_dir)
        spec = repo or RepoSpec()
        self.repo_full_name = spec.full_name
        self.branch = spec.branch or "main"
        self.license = spec.license_name
        self.matched_categories = list(spec.matched_categories)
        self._repo_url = f"https://github.com/{spec.full_name}" if spec.full_name else ""
        self._file_list: list[dict[str, Any]] = []
        self._manifest: list[dict[str, Any]] = []

    def _list_repo_tree(self) -> list[dict[str, Any]]:
        """List all files in the repo tree via gh api."""
        try:
            data = _gh_api_json(
                [
                    f"repos/{self.repo_full_name}/git/trees/{self.branch}?recursive=1",
                ]
            )
            return data.get("tree", [])
        except Exception:
            return []

    def download(self) -> None:
        """Download data files from the repo to the raw directory."""
        if not self.repo_full_name:
            return

        # Check if files already downloaded
        existing = list(self._raw_dir.glob("*"))
        if existing:
            return

        tree = self._list_repo_tree()
        if not tree:
            return

        # Also fetch repo metadata for provenance
        try:
            repo_info = _gh_api_json([f"repos/{self.repo_full_name}"])
            self._repo_sha = repo_info.get("pushed_at", "")
        except Exception:
            self._repo_sha = ""

        owner, _, repo = self.repo_full_name.partition("/")

        for entry in tree:
            path = entry.get("path", "")
            if not path or entry.get("type") != "blob":
                continue
            if _should_skip_path(path) or not _is_data_file(path):
                continue

            size = entry.get("size", 0)
            if size > _MAX_FILE_SIZE_BYTES:
                continue

            # Download via raw URL
            url = _raw_download_url(owner, repo, self.branch, path)
            safe_name = path.replace("/", "_")
            target = self._raw_dir / safe_name

            try:
                import urllib.request

                urllib.request.urlretrieve(url, target)
                self._file_list.append(
                    {
                        "path": path,
                        "size": size,
                        "sha": entry.get("sha", ""),
                        "local_file": safe_name,
                    }
                )
            except Exception:
                pass

    def extract(self) -> list[dict[str, Any]]:
        """Extract data from downloaded files into intermediate dicts."""
        if not self._file_list:
            # Scan raw dir for downloaded files
            for f in self._raw_dir.iterdir():
                if f.is_file() and _is_data_file(f.name):
                    self._file_list.append({"path": f.name, "local_file": f.name, "size": f.stat().st_size, "sha": ""})

        records: list[dict[str, Any]] = []
        for file_info in self._file_list:
            local_path = self._raw_dir / file_info["local_file"]
            if not local_path.exists():
                continue
            ext = local_path.suffix.lower()

            if ext in {".csv", ".tsv"}:
                rows, classification = _classify_csv(local_path)
                records.append(
                    {
                        "type": "csv",
                        "classification": classification,
                        "rows": rows,
                        "file_info": file_info,
                    }
                )
            elif ext in (".json", ".jsonl"):
                try:
                    if ext == ".jsonl":
                        data = []
                        with open(local_path, encoding="utf-8", errors="replace") as f:
                            for line in f:
                                if line.strip():
                                    data.append(json.loads(line))
                    else:
                        with open(local_path, encoding="utf-8", errors="replace") as f:
                            data = json.load(f)
                    records.append(
                        {
                            "type": "json",
                            "data": data,
                            "file_info": file_info,
                        }
                    )
                except json.JSONDecodeError, Exception:
                    continue

        return records

    def convert_to_chatml(self, raw_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Convert extracted intermediate dicts to ChatML records."""
        records: list[dict[str, Any]] = []

        for item in raw_data:
            file_info = item.get("file_info", {})
            file_path = file_info.get("path", "")
            item_type = item.get("type", "unknown")

            def provenance_fn(file_path: str = file_path, item_type: str = item_type) -> dict[str, Any]:
                return self._build_provenance(
                    source_url=f"{self._repo_url}/blob/{self.branch}/{file_path}",
                    access_method="github",
                    original_format=item_type,
                    transformations=["download", "extract", "convert_to_chatml", "validate"],
                )

            source_name = self.repo_full_name or self.dataset_name

            if item["type"] == "csv":
                csv_records = _csv_to_chatml_records(
                    item["rows"],
                    source_name,
                    provenance_fn,
                )
                records.extend(csv_records)
            elif item["type"] == "json":
                json_records = _json_to_chatml_records(
                    item["data"],
                    source_name,
                    provenance_fn,
                )
                records.extend(json_records)

        return records
