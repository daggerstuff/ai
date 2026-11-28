#!/usr/bin/env python3
"""Fail when a new duplicate Python module group appears in the repository.

The repository carries large-scale module duplication: identical file content is
tracked at several paths. A committed baseline pins the current set of duplicate
groups and this guard fails only when HEAD contains a group the baseline does not
know about, so the deduplication campaign can delete duplicates freely while new
duplication is refused.

A group is identified by its blob id in ``git ls-tree -r HEAD``, and its
signature is the sorted list of paths sharing that blob. Two path sets that
differ in any member are different groups, so adding a third copy of an existing
file is a new group and fails.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

BASELINE_FILENAME = "duplicate_python_modules_baseline.json"
PYTHON_SUFFIX = ".py"
EXCLUDED_BASENAME = "__init__.py"
EXCLUDED_PREFIX = "tools/DataDesigner/"
DUPLICATE_THRESHOLD = 2
LS_TREE_METADATA_FIELDS = 3


def find_repo_root(start: Path) -> Path:
    """Return the closest ancestor of ``start`` that contains a ``.git`` entry."""
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    raise SystemExit(f"no git repository found at or above {start}")


def read_tree(root: Path) -> list[str]:
    """Return the raw ``git ls-tree -r HEAD`` lines for ``root``."""
    completed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)
    return completed.stdout.splitlines()


def parse_entry(line: str) -> tuple[str, str] | None:
    """Split one ``ls-tree`` line into ``(blob, path)`` for tracked Python files."""
    metadata, separator, path = line.partition("\t")
    if not separator or not path.endswith(PYTHON_SUFFIX):
        return None
    fields = metadata.split()
    if len(fields) < LS_TREE_METADATA_FIELDS:
        return None
    return fields[2], path


def is_excluded(path: str) -> bool:
    """Report whether ``path`` is a legitimate repeat rather than a duplicate."""
    return path.rsplit("/", maxsplit=1)[-1] == EXCLUDED_BASENAME or path.startswith(EXCLUDED_PREFIX)


def collect_groups(root: Path) -> list[tuple[str, ...]]:
    """Return the sorted signatures of every duplicate group present at HEAD."""
    paths_by_blob: dict[str, list[str]] = defaultdict(list)
    for line in read_tree(root):
        entry = parse_entry(line)
        if entry is None:
            continue
        blob, path = entry
        if is_excluded(path):
            continue
        paths_by_blob[blob].append(path)
    signatures = [tuple(sorted(paths)) for paths in paths_by_blob.values() if len(paths) >= DUPLICATE_THRESHOLD]
    return sorted(signatures)


def load_baseline(path: Path) -> set[tuple[str, ...]]:
    """Return the duplicate group signatures recorded in the baseline file."""
    if not path.is_file():
        raise SystemExit(f"baseline not found: {path} (run with --update to create it)")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"baseline is not valid JSON: {path}: {error}") from error
    groups = payload.get("groups")
    if not isinstance(groups, list):
        raise SystemExit(f"baseline has no groups list: {path}")
    return {tuple(sorted(str(item) for item in group)) for group in groups}


def write_baseline(path: Path, signatures: Sequence[tuple[str, ...]]) -> None:
    """Rewrite the baseline file from ``signatures``."""
    payload = {
        "generatedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "groupCount": len(signatures),
        "groups": [list(signature) for signature in signatures],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the guard and return the process exit code."""
    parser = argparse.ArgumentParser(description="Fail when new duplicate Python modules appear at HEAD.")
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="repository root to inspect (defaults to this script's repository)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="baseline JSON path (defaults to the file beside this script)",
    )
    parser.add_argument("--update", action="store_true", help="rewrite the baseline from HEAD instead of checking it")
    args = parser.parse_args(argv)

    baseline_path = args.baseline or Path(__file__).resolve().parent / BASELINE_FILENAME
    root = args.root.resolve() if args.root is not None else find_repo_root(Path(__file__).resolve().parent)
    signatures = collect_groups(root)

    if args.update:
        write_baseline(baseline_path, signatures)
        sys.stdout.write(f"Baseline updated: {len(signatures)} duplicate groups written to {baseline_path}\n")
        return 0

    known = load_baseline(baseline_path)
    new_groups = [signature for signature in signatures if signature not in known]
    known_seen = sum(1 for signature in signatures if signature in known)
    for signature in new_groups:
        sys.stdout.write("NEW: " + ", ".join(signature) + "\n")
    sys.stdout.write(f"New duplicate groups: {len(new_groups)}; known groups seen at HEAD: {known_seen}\n")
    return 1 if new_groups else 0


if __name__ == "__main__":
    raise SystemExit(main())
