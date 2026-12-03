#!/usr/bin/env python3
"""Fail when a new duplicate Python module group appears in the repository.

The repository carries large-scale module duplication: identical file content is
tracked at several paths. A committed baseline pins the current set of duplicate
groups and this guard fails only when HEAD contains a group the baseline does not
know about, so the deduplication campaign can delete duplicates freely while new
duplication is refused.

A group is a blob id together with the paths that share it in
``git ls-tree -r HEAD``. The baseline records both, so a group at HEAD passes
when all of its paths belong to one baseline group carrying the same blob.
Deleting copies from a group therefore stays allowed, while adding a path, or a
set of paths that became identical to each other under new content, is a new
group and fails.
"""

from __future__ import annotations

import argparse
import json
import os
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
# Variables that point git at a repository other than the one named by -C: a
# hook or a parent repository can export them, and then the tree this guard
# reads is not the tree it was asked about.
GIT_REPOSITORY_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_COMMON_DIR",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_NAMESPACE",
)

DuplicateGroup = tuple[str, tuple[str, ...]]


def find_repo_root(start: Path) -> Path:
    """Return the closest ancestor of ``start`` that contains a ``.git`` entry."""
    for candidate in (start, *start.parents):
        if (candidate / ".git").exists():
            return candidate
    raise SystemExit(f"no git repository found at or above {start}")


def git_environment() -> dict[str, str]:
    """Return the environment for git with repository-location overrides removed."""
    return {name: value for name, value in os.environ.items() if name not in GIT_REPOSITORY_VARIABLES}


def read_tree(root: Path) -> list[str]:
    """Return the raw ``git ls-tree -r -z HEAD`` entries for ``root``."""
    completed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "-z", "HEAD"],
        capture_output=True,
        check=False,
        env=git_environment(),
    )
    if completed.returncode != 0:
        sys.stderr.write(completed.stderr.decode("utf-8", "surrogateescape"))
        raise SystemExit(completed.returncode)
    entries = completed.stdout.split(b"\0")
    return [entry.decode("utf-8", "surrogateescape") for entry in entries if entry]


def parse_entry(entry: str) -> tuple[str, str] | None:
    """Split one NUL-delimited ``ls-tree`` entry into ``(blob, path)`` for tracked Python files."""
    metadata, separator, path = entry.partition("\t")
    if not separator or not path.endswith(PYTHON_SUFFIX):
        return None
    fields = metadata.split()
    if len(fields) < LS_TREE_METADATA_FIELDS:
        return None
    return fields[2], path


def is_excluded(path: str) -> bool:
    """Report whether ``path`` is a legitimate repeat rather than a duplicate."""
    return path.rsplit("/", maxsplit=1)[-1] == EXCLUDED_BASENAME or path.startswith(EXCLUDED_PREFIX)


def collect_groups(root: Path) -> list[DuplicateGroup]:
    """Return every duplicate group present at HEAD, ordered by blob and paths."""
    paths_by_blob: dict[str, list[str]] = defaultdict(list)
    for entry in read_tree(root):
        parsed = parse_entry(entry)
        if parsed is None:
            continue
        blob, path = parsed
        if is_excluded(path):
            continue
        paths_by_blob[blob].append(path)
    groups = [
        (blob, tuple(sorted(paths))) for blob, paths in paths_by_blob.items() if len(paths) >= DUPLICATE_THRESHOLD
    ]
    return sorted(groups)


def load_baseline(path: Path) -> list[tuple[str, frozenset[str]]]:
    """Return the ``(blob, paths)`` groups recorded in the baseline file."""
    if not path.is_file():
        raise SystemExit(f"baseline not found: {path} (run with --update to create it)")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"baseline is not valid JSON: {path}: {error}") from error
    groups = payload.get("groups")
    if not isinstance(groups, list):
        raise SystemExit(f"baseline has no groups list: {path}")
    entries: list[tuple[str, frozenset[str]]] = []
    for group in groups:
        if not isinstance(group, dict):
            raise SystemExit(f"baseline group is not an object: {path}: {group!r}")
        blob = group.get("blob")
        paths = group.get("paths")
        if not isinstance(blob, str) or not isinstance(paths, list):
            raise SystemExit(f"baseline group needs a blob and a paths list: {path}: {group!r}")
        entries.append((blob, frozenset(str(item) for item in paths)))
    return entries


def is_known(group: DuplicateGroup, baseline: Sequence[tuple[str, frozenset[str]]]) -> bool:
    """Report whether ``group`` survives inside one baseline group with the same blob."""
    blob, paths = group
    members = set(paths)
    return any(known_blob == blob and members <= known_paths for known_blob, known_paths in baseline)


def write_baseline(path: Path, groups: Sequence[DuplicateGroup]) -> None:
    """Rewrite the baseline file from ``groups``."""
    payload = {
        "generatedAt": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "groupCount": len(groups),
        "groups": [{"blob": blob, "paths": list(paths)} for blob, paths in groups],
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
    parser.add_argument(
        "--update",
        action="store_true",
        help=(
            "rewrite the baseline from HEAD instead of checking it. A deletion-only change "
            "does NOT need this: a shrunken group stays known because its paths remain a "
            "subset of the baseline group. Re-pinning there only creates merge conflicts "
            "when several such branches land together."
        ),
    )
    args = parser.parse_args(argv)

    baseline_path = args.baseline or Path(__file__).resolve().parent / BASELINE_FILENAME
    root = args.root.resolve() if args.root is not None else find_repo_root(Path(__file__).resolve().parent)
    groups = collect_groups(root)

    if args.update:
        write_baseline(baseline_path, groups)
        sys.stdout.write(f"Baseline updated: {len(groups)} duplicate groups written to {baseline_path}\n")
        return 0

    baseline = load_baseline(baseline_path)
    new_groups = [group for group in groups if not is_known(group, baseline)]
    known_seen = len(groups) - len(new_groups)
    for _, paths in new_groups:
        sys.stdout.write("NEW: " + ", ".join(paths) + "\n")
    sys.stdout.write(f"New duplicate groups: {len(new_groups)}; known groups seen at HEAD: {known_seen}\n")
    return 1 if new_groups else 0


if __name__ == "__main__":
    raise SystemExit(main())
