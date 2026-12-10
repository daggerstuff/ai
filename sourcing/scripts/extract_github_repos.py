#!/usr/bin/env python3
"""Batch extraction script for GitHub repos identified in the hackathon research map.

Reads the github_hackathon_map.json produced by PIX-4238, processes the top-N
repos using the GitHubRepoAdapter, and outputs standardized ChatML JSONL files.

Usage:
    uv run python -m ai.sourcing.scripts.extract_github_repos [options]

Options:
    --map PATH        Path to github_hackathon_map.json (default: ai/training/research/github_hackathon_map.json)
    --output-dir DIR  Output directory for converted JSONL (default: ai/data/raw/github_extracted)
    --top N           Process only the top N repos by score (default: 10)
    --repo NAME       Process a specific repo by full_name (e.g., "owner/repo")
    --dry-run         List repos that would be processed without downloading
    --list            List repos in the map and exit
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

from ai.pipelines.data_processing.dataset_adapters.github_repo_adapter import GitHubRepoAdapter, RepoSpec

_DEFAULT_MAP = "ai/training/research/github_hackathon_map.json"
_DEFAULT_OUTPUT = "ai/data/raw/github_extracted"


def load_repo_map(map_path: Path) -> list[dict]:
    """Load and return repos from the hackathon map, sorted by score."""
    with open(map_path, encoding="utf-8") as f:
        data = json.load(f)

    repos = data.get("repos", [])
    repos.sort(key=lambda r: r.get("score", 0), reverse=True)
    return repos


def _parse_args() -> argparse.Namespace:
    """Parse command-line options for GitHub repo extraction."""
    parser = argparse.ArgumentParser(
        description="Extract data from GitHub repos identified in the hackathon research map",
    )
    parser.add_argument("--map", default=_DEFAULT_MAP, help="Path to github_hackathon_map.json")
    parser.add_argument("--output-dir", default=_DEFAULT_OUTPUT, help="Output directory")
    parser.add_argument("--top", type=int, default=10, help="Process only top N repos by score")
    parser.add_argument("--repo", default=None, help="Process a specific repo by full_name")
    parser.add_argument("--dry-run", action="store_true", help="List repos without downloading")
    parser.add_argument("--list", action="store_true", help="List repos and exit")
    return parser.parse_args()


def _select_repos(map_path: Path, repo_name: str | None, top: int) -> list[dict]:
    """Load the repo map and filter by explicit repo name or top N score."""
    if not map_path.exists():
        print(f"Error: Map file not found: {map_path}", file=sys.stderr)
        sys.exit(1)

    repos = load_repo_map(map_path)
    print(f"Loaded {len(repos)} repos from {map_path}")

    if not repo_name:
        return repos[:top]

    filtered = [r for r in repos if r["full_name"] == repo_name]
    if not filtered:
        print(f"Repo '{repo_name}' not found in map.", file=sys.stderr)
        sys.exit(1)
    return filtered


def _print_repo_list(repos: list[dict]) -> None:
    """Print tabular repo list."""
    print(f"\n{'Score':>6}  {'Repo':<60} {'Categories':<30}")
    print(f"{'─' * 6}  {'─' * 60} {'─' * 30}")
    for r in repos:
        cats = ", ".join(r.get("matched_categories", []))
        print(f"{r.get('score', 0):>6.1f}  {r['full_name']:<60} {cats:<30}")


def _print_dry_run(repos: list[dict]) -> None:
    """Print dry-run summary of repos that would be processed."""
    print(f"\nWould process {len(repos)} repos:")
    for r in repos:
        size_kb = r.get("size_kb", 0)
        print(f"  [{r.get('score', 0):.1f}] {r['full_name']} ({size_kb} KB)")


def _sanitize_dataset_name(full_name: str) -> str:
    """Build a filesystem/identifier-safe dataset name from owner/repo."""
    safe_name = full_name.replace("/", "_")
    if safe_name.isidentifier():
        return safe_name
    return "".join(c if c.isalnum() or c == "_" else "_" for c in safe_name)


def _extract_single_repo(repo: dict, output_dir: Path) -> tuple[str, int | str | None]:
    """Extract a single repository and return (status, detail)."""
    full_name = repo["full_name"]
    score = repo.get("score", 0)
    branch = repo.get("default_branch", "main")
    license_name = repo.get("license", "")
    categories = repo.get("matched_categories", [])
    size_kb = repo.get("size_kb", 0)

    print(f"--- [{score:.1f}] {full_name} ({size_kb} KB) ---")
    print(f"  Categories: {', '.join(categories)}")
    print(f"  License: {license_name or 'none'} | Branch: {branch}")

    try:
        adapter = GitHubRepoAdapter(
            _sanitize_dataset_name(full_name),
            output_dir,
            repo=RepoSpec(
                full_name=full_name,
                branch=branch,
                license_name=license_name,
                matched_categories=tuple(categories),
            ),
        )
        result = adapter.run()
        if not (result and result.exists()):
            print("  SKIP: no output")
            return "skipped", None

        with result.open(encoding="utf-8") as _f:
            count = sum(1 for _ in _f)
        if count > 0:
            print(f"  OK: {count} records -> {result}")
            return "succeeded", count

        print("  SKIP: 0 records (no recognized data files)")
        return "skipped", None
    except Exception as e:
        print(f"  FAIL: {e}")
        traceback.print_exc()
        return "failed", str(e)


def _print_summary(
    succeeded: list[tuple[str, int]],
    skipped: list[str],
    failed: list[tuple[str, str]],
) -> None:
    """Print extraction run summary."""
    print(f"{'=' * 70}")
    print(f"  Summary: {len(succeeded)} succeeded, {len(skipped)} skipped, {len(failed)} failed")
    if succeeded:
        total_records = sum(c for _, c in succeeded)
        print(f"  Total records extracted: {total_records}")
        for name, count in succeeded:
            print(f"    {name}: {count} records")
    if skipped:
        print(f"  Skipped (no data found): {', '.join(skipped)}")
    if failed:
        print(f"  Failed: {', '.join(n for n, _ in failed)}")
    print(f"{'=' * 70}")


def main() -> None:
    """Run GitHub repository batch extraction CLI."""
    args = _parse_args()
    repos = _select_repos(Path(args.map), args.repo, args.top)

    if args.list:
        _print_repo_list(repos)
        return

    if args.dry_run:
        _print_dry_run(repos)
        return

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'=' * 70}")
    print(f"  GitHub Repo Extraction Pipeline — {len(repos)} repo(s)")
    print(f"  Output: {output_dir}")
    print(f"{'=' * 70}\n")

    succeeded: list[tuple[str, int]] = []
    failed: list[tuple[str, str]] = []
    skipped: list[str] = []

    for repo in repos:
        full_name = repo["full_name"]
        status, detail = _extract_single_repo(repo, output_dir)
        if status == "succeeded" and isinstance(detail, int):
            succeeded.append((full_name, detail))
        elif status == "failed":
            failed.append((full_name, str(detail)))
        else:
            skipped.append(full_name)
        print()

    _print_summary(succeeded, skipped, failed)


if __name__ == "__main__":
    main()
