#!/usr/bin/env python3
"""Keep the duplicate-module gate non-vacuous once its baseline reaches zero.

``scripts/ci/check_duplicate_python_modules.py`` compares HEAD against a committed
baseline, and the deduplication campaign pins that baseline at ``groupCount: 0``. A
terminal state is vacuous: it reports "no new groups" no matter what is reintroduced,
so it cannot detect a regression on its own. This script is the guard that keeps the
gate meaningful. It re-checks HEAD against the frozen pre-campaign baseline shipped
beside it (96 groups) and lets the real guard deliver the verdict, so the two checks
cannot disagree about what counts as new duplication.

It then disposes each frozen group at HEAD: ``fully-deleted`` (no path survives),
``blob-changed`` (every path survives but content drifted, which is neither the frozen
duplication nor a deletion and so is reported instead of counted as either),
``STILL-DUPLICATE`` (2+ survive) and ``shrunk-to-1`` (exactly one survivor). Only
``NEW duplicate groups introduced at HEAD`` decides the gate, and it must be 0.

The frozen baseline is immutable: this script never rewrites it and never passes
``--update`` to the guard. It creates no git worktree, prunes none and deletes nothing,
so it is safe while sibling sessions own worktrees in the same repository. HEAD comes
from ``git ls-tree -r HEAD`` when git can describe it and from a working-tree walk
otherwise, so it also works on a shallow ``actions/checkout`` materialization.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

FROZEN_FILENAME = "frozen_baseline.json"
FROZEN_FILENAME_ALT = "frozen-baseline.json"
GUARD_REL_PATH = "scripts/ci/check_duplicate_python_modules.py"
PYTHON_SUFFIX = ".py"
DUPLICATE_THRESHOLD = 2
LS_TREE_FIELDS = 3
DETAIL_LIMIT = 40
NEW_COUNT_PATTERN = re.compile(r"New duplicate groups: (\d+)")
BUCKET_ORDER = ("fully-deleted", "blob-changed", "shrunk-to-1", "STILL-DUPLICATE")
DETAIL_BUCKETS = frozenset({"blob-changed", "STILL-DUPLICATE"})
WALK_SKIP = {".git", "__pycache__", "node_modules", ".venv", "venv", ".cache"}


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run ``command`` and capture its output without raising on a non-zero exit."""
    return subprocess.run(command, capture_output=True, check=False, encoding="utf-8", errors="surrogateescape")


def head_blobs(root: Path) -> dict[str, str] | None:
    """Return ``path -> blob`` for HEAD, or ``None`` when git cannot describe HEAD for ``root``."""
    completed = run(["git", "-C", str(root), "ls-tree", "-r", "-z", "HEAD"])
    if completed.returncode != 0:
        return None
    blobs: dict[str, str] = {}
    for entry in completed.stdout.split("\0"):
        metadata, separator, path = entry.partition("\t")
        fields = metadata.split()
        if separator and len(fields) >= LS_TREE_FIELDS:
            blobs[path] = fields[2]
    return blobs


def head_label(root: Path) -> str:
    """Return the short HEAD ref for ``root``, or ``(worktree)`` when no git ref is readable."""
    completed = run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"])
    ref = completed.stdout.strip()
    return ref if completed.returncode == 0 and ref else "(worktree)"


def worktree_paths(root: Path) -> set[str]:
    """Return repo-relative ``.py`` paths found by walking ``root``, when git gives no tree."""
    found: set[str] = set()
    for directory, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(name for name in dirnames if name not in WALK_SKIP)
        found.update(
            Path(directory, name).relative_to(root).as_posix() for name in filenames if name.endswith(PYTHON_SUFFIX)
        )
    return found


def resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path]:
    """Return the ``(repo root, frozen baseline, guard)`` triple this run should use."""
    repo_root = args.repo.resolve() if args.repo is not None else first_git_repo(Path.cwd(), Path(__file__).parent)
    beside = Path(__file__).resolve().parent
    if args.frozen is not None:
        frozen = args.frozen.resolve()
    else:
        frozen = first_file(beside, FROZEN_FILENAME, FROZEN_FILENAME_ALT)
    guard = args.guard.resolve() if args.guard is not None else repo_root / GUARD_REL_PATH
    return repo_root, frozen, guard


def first_git_repo(start: Path, fallback: Path) -> Path:
    """Return the closest repository at or above ``start``, else the one at or above ``fallback``."""
    for origin in (start, fallback):
        for candidate in (origin, *origin.parents):
            if (candidate / ".git").exists():
                return candidate
    return start


def first_file(directory: Path, *names: str) -> Path:
    """Return the first of ``names`` that exists in ``directory``, else the last candidate."""
    for name in names:
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return directory / names[-1]


def load_groups(path: Path) -> list[dict]:
    """Return the frozen baseline groups, failing loudly when the file is unusable."""
    if not path.is_file():
        raise SystemExit(f"frozen baseline not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"frozen baseline is not valid JSON: {path}: {error}") from error
    groups = payload.get("groups") if isinstance(payload, dict) else None
    if not isinstance(groups, list):
        raise SystemExit(f"frozen baseline has no groups list: {path}")
    return [group for group in groups if isinstance(group, dict) and isinstance(group.get("paths"), list)]


def classify(group: dict, live: int, blobs: dict[str, str] | None) -> str:
    """Return the disposition bucket for ``group`` given how many of its paths survive at HEAD."""
    paths = [str(path) for path in group["paths"]]
    if live == 0:
        return "fully-deleted"
    if live < len(paths):
        return "STILL-DUPLICATE" if live >= DUPLICATE_THRESHOLD else "shrunk-to-1"
    if blobs is None:
        return "STILL-DUPLICATE" if live >= DUPLICATE_THRESHOLD else "shrunk-to-1"
    blob = str(group.get("blob"))
    if any(blobs.get(path) != blob for path in paths):
        return "blob-changed"
    return "STILL-DUPLICATE" if live >= DUPLICATE_THRESHOLD else "shrunk-to-1"


Row = tuple[str, dict, int, int]


def build_rows(groups: list[dict], blobs: dict[str, str] | None, walked: set[str]) -> list[Row]:
    """Return one ``(bucket, group, live, gone)`` row per frozen group against HEAD."""
    present = blobs if blobs is not None else walked
    rows: list[Row] = []
    for group in groups:
        paths = [str(path) for path in group["paths"]]
        live = sum(1 for path in paths if path in present)
        rows.append((classify(group, live, blobs), group, live, len(paths) - live))
    return rows


def parse_new_count(stdout: str) -> int | None:
    """Return the guard's new-group count, or ``None`` when it printed no count line."""
    match = NEW_COUNT_PATTERN.search(stdout)
    return None if match is None else int(match.group(1))


def detail_lines(rows: list[Row]) -> list[str]:
    """Return the per-group listing for the buckets a reviewer has to see."""
    lines: list[str] = []
    interesting = [row for row in rows if row[0] in DETAIL_BUCKETS]
    for bucket, group, live, gone in interesting[:DETAIL_LIMIT]:
        lines.append(f"  {bucket} live={live} gone={gone} blob={group.get('blob')}")
        lines.extend(f"    {path}" for path in group["paths"])
    remainder = len(interesting) - DETAIL_LIMIT
    if remainder > 0:
        lines.append(f"  ... +{remainder} more")
    return lines


def main(argv: list[str] | None = None) -> int:
    """Run the frozen-baseline regression check and return the process exit code."""
    parser = argparse.ArgumentParser(description="Re-check HEAD against the frozen pre-campaign duplicate baseline.")
    parser.add_argument("--repo", type=Path, default=None, help="repository root (defaults to this script's repo)")
    parser.add_argument(
        "--frozen", type=Path, default=None, help="frozen baseline JSON (defaults to the file beside this script)"
    )
    parser.add_argument(
        "--guard",
        type=Path,
        default=None,
        help="guard script (defaults to scripts/ci/check_duplicate_python_modules.py)",
    )
    parser.add_argument("--quiet", action="store_true", help="omit the per-group detail listing")
    args = parser.parse_args(argv)

    repo_root, frozen_path, guard_path = resolve_paths(args)
    groups = load_groups(frozen_path)
    blobs = head_blobs(repo_root)
    walked: set[str] = set() if blobs is not None else worktree_paths(repo_root)
    rows = build_rows(groups, blobs, walked)
    counts = Counter(row[0] for row in rows)
    guard = run([sys.executable, str(guard_path), "--root", str(repo_root), "--baseline", str(frozen_path)])
    new_count = parse_new_count(guard.stdout)

    sys.stdout.write(
        f"=== GUARD at {head_label(repo_root)} using frozen pre-campaign baseline ({len(groups)} groups) ===\n"
    )
    sys.stdout.write(guard.stdout)
    sys.stdout.write(guard.stderr)
    sys.stdout.write(f"guard exit code: {guard.returncode}\n")
    sys.stdout.write(f"\n=== DISPOSITION of the {len(groups)} frozen groups at HEAD ===\n")
    for bucket in BUCKET_ORDER:
        sys.stdout.write(f"  {bucket:<15} {counts[bucket]}\n")
    if not args.quiet:
        sys.stdout.writelines(f"{line}\n" for line in detail_lines(rows))
    sys.stdout.write(f"\n=== NEW duplicate groups introduced at HEAD: {'?' if new_count is None else new_count} ===\n")
    sys.stdout.write("N must be 0 for the gate to pass; any value above 0 fails this script.\n")
    if new_count is None:
        sys.stdout.write(f"the guard printed no count line (exit code {guard.returncode}); treat this as a failure\n")
        return 1
    return 0 if new_count == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
