"""Leaderboard CLI: ``python -m epigenetics.scripts.leaderboard_report``.

Scans a results directory for ``*.json`` result records, rejects invalid
ones with a clear error, and writes the leaderboard. Wired to ``make
report`` for regenerating the checked-in leaderboard from results files
alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from epigenetics.benchmark.report import (
    TASK_SUITE_PATH,
    load_task_suite,
    render_html,
    render_markdown,
)
from epigenetics.benchmark.results import ResultError, load_results

DEFAULT_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
DEFAULT_OUT = Path("docs/research/epigenetics/leaderboard.md")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="markdown output path")
    parser.add_argument("--html-out", type=Path, default=None, help="optional HTML output path")
    parser.add_argument("--task-suite", type=Path, default=TASK_SUITE_PATH)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if any result file is rejected (default: warn and continue)",
    )
    args = parser.parse_args(argv)

    try:
        suite = load_task_suite(args.task_suite)
        results, errors = load_results(args.results_dir)
    except ResultError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    for err in errors:
        print(f"rejected: {err}", file=sys.stderr)
    if args.strict and errors:
        print(f"error: {len(errors)} result file(s) rejected under --strict", file=sys.stderr)
        return 1
    if not results:
        print("error: no valid results to render", file=sys.stderr)
        return 1

    markdown = render_markdown(results, suite)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(markdown)
    print(f"wrote {args.out} ({len(results)} result(s), {len(errors)} rejected)")

    if args.html_out:
        args.html_out.write_text(render_html(results, suite))
        print(f"wrote {args.html_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
