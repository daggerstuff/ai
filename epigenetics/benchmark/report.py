"""Leaderboard rendering for benchmark results (PIX-5239).

Renders validated ``BenchmarkResult`` records into a markdown leaderboard
plus per-task detail sections, and a minimal HTML variant. Results are
scored against the pass bars declared in ``task_suite.yaml`` — a result
below its task's bar is marked and sorted last, never hidden.
"""

from __future__ import annotations

import html
import math
import re
from pathlib import Path

import yaml

from epigenetics.benchmark.results import BenchmarkResult, ResultError, load_results

TASK_SUITE_PATH = Path(__file__).with_name("task_suite.yaml")

# Metric used to rank rows within a task when several are reported.
# Preference order: the task's first higher-is-better pass-bar metric,
# else first lower-is-better pass-bar metric, else first metric alphabetically.
_RANK_METRICS = ("pearson_r", "auprc", "roc_auc", "median_ae", "mae", "imputation_mae")


def load_task_suite(path: str | Path = TASK_SUITE_PATH) -> dict:
    """Load the task suite YAML; returns ``{task_id: task_spec}``."""
    data = yaml.safe_load(Path(path).read_text())
    return {t["id"]: t for t in data["tasks"]}


def _metric_direction(task_spec: dict | None, metric: str) -> str:
    if task_spec:
        metrics = task_spec.get("metrics", [])
        for m in metrics:
            if m["name"] == metric:
                return m.get("direction", "report")
        # A pass bar may name a per-level output of a declared metric
        # (imputation_mae -> mae_at_30pct); that output inherits the
        # declared metric's direction instead of falling back to "report".
        for m in metrics:
            pattern = m.get("expands_to")
            if pattern and re.fullmatch(pattern, metric):
                return m.get("direction", "report")
    return "report"


def _rank_metric(result: BenchmarkResult) -> tuple[float, str]:
    """Pick the ranking metric for a result: first _RANK_METRICS hit, else first."""
    names = list(result.metric_values)
    for candidate in _RANK_METRICS:
        if candidate in names:
            return float(result.metric_values[candidate]), candidate
    return float(result.metric_values[sorted(names)[0]]), sorted(names)[0]


def _passes_bar(result: BenchmarkResult, suite: dict) -> bool | None:
    """True/False against every declared pass bar; None when the task is
    unknown or none of its declared bars can be evaluated for this record."""
    spec = suite.get(result.task)
    if not spec:
        return None
    bars = spec.get("pass_bar") or {}
    checked = 0
    for name, threshold in bars.items():
        if name not in result.metric_values:
            continue
        direction = _metric_direction(spec, name)
        value = float(result.metric_values[name])
        checked += 1
        ok = value <= threshold if direction == "lower_is_better" else value >= threshold
        if not ok:
            return False
    return True if checked else None


def _leaderboard_order(results: list[BenchmarkResult], suite: dict) -> list[BenchmarkResult]:
    """Rank by pass status, then by the ranking metric's declared direction.

    A failed record never outranks a passing one, and within a group the
    better score comes first: ascending for ``lower_is_better`` metrics
    (MAE and other errors), descending otherwise.
    """

    def key(r: BenchmarkResult) -> tuple[float, float, str, str, int]:
        spec = suite.get(r.task, {})
        score, rank_name = _rank_metric(r)
        primary = score if _metric_direction(spec, rank_name) == "lower_is_better" else -score
        if math.isnan(primary):
            primary = math.inf
        failed = 1.0 if _passes_bar(r, suite) is False else 0.0
        return (failed, primary, r.model, r.split_id, r.seed)

    return sorted(results, key=key)


def _fmt(value: float) -> str:
    if math.isnan(value):
        return "n/a"
    return f"{value:.4f}"


def render_markdown(results: list[BenchmarkResult], suite: dict | None = None) -> str:
    """Render the leaderboard: summary table + per-task detail."""
    suite = suite if suite is not None else load_task_suite()
    if not results:
        return "# Epigenetics benchmark leaderboard\n\n_No valid results._\n"

    lines = [
        "# Epigenetics benchmark leaderboard",
        "",
        "Generated from validated result records (`epigenetics/benchmark/results.py`).",
        "A record without a manifest hash or seed is rejected, not displayed.",
        "",
        "## Summary",
        "",
        "| Task | Model | Split | Seed | Rank metric | Score | Pass bar |",
        "|---|---|---|---|---|---|---|",
    ]
    task_ids = sorted({r.task for r in results})
    for task in task_ids:
        rows = _leaderboard_order([r for r in results if r.task == task], suite)
        for r in rows:
            score, rank_name = _rank_metric(r)
            passed = _passes_bar(r, suite)
            mark = {True: "pass", False: "FAIL", None: "—"}[passed]
            spec = suite.get(task, {})
            bar = (spec.get("pass_bar") or {}).get(rank_name)
            lines.append(
                f"| {task} | `{r.model}` | {r.split_id} | {r.seed} | "
                f"{rank_name} | {_fmt(score)} ({mark}) | "
                f"{_fmt(float(bar)) if bar is not None else '—'} |"
            )
    lines += ["", "## Per-task detail", ""]
    for task in task_ids:
        spec = suite.get(task, {})
        rows = sorted(
            (r for r in results if r.task == task),
            key=lambda r: (r.model, r.split_id, r.seed),
        )
        lines += [
            f"### {task}",
            "",
            f"_{spec.get('name', task)}_",
            "",
        ]
        metric_names = sorted({m for r in rows for m in r.metric_values})
        header = "| Model | Split | Seed | " + " | ".join(metric_names) + " | Manifest |"
        lines += [header, "|" + "---|" * (4 + len(metric_names))]
        for r in rows:
            cells = " | ".join(_fmt(float(r.metric_values.get(m, float("nan")))) for m in metric_names)
            lines.append(f"| `{r.model}` | {r.split_id} | {r.seed} | {cells} | `{r.manifest_hash[:12]}` |")
        if spec.get("biological_meaning"):
            lines += ["", f"> {spec['biological_meaning'].strip()}"]
        lines.append("")
    return "\n".join(lines)


def render_html(results: list[BenchmarkResult], suite: dict | None = None) -> str:
    """Minimal HTML leaderboard mirroring the markdown structure."""
    suite = suite if suite is not None else load_task_suite()
    esc = html.escape
    parts = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Epigenetics benchmark leaderboard</title>",
        "<style>body{font-family:sans-serif;margin:2em}table{border-collapse:collapse}"
        "td,th{border:1px solid #ccc;padding:4px 8px}.fail{color:#b00;font-weight:bold}</style>",
        "</head><body><h1>Epigenetics benchmark leaderboard</h1>",
    ]
    for task in sorted({r.task for r in results}):
        spec = suite.get(task, {})
        parts.append(f"<h2>{esc(task)}</h2><p><em>{esc(spec.get('name', ''))}</em></p>")
        rows = _leaderboard_order([r for r in results if r.task == task], suite)
        metric_names = sorted({m for r in rows for m in r.metric_values})
        parts.append(
            "<table><tr><th>Model</th><th>Split</th><th>Seed</th>"
            + "".join(f"<th>{esc(m)}</th>" for m in metric_names)
            + "<th>Pass</th></tr>"
        )
        for r in rows:
            passed = _passes_bar(r, suite)
            cls = ' class="fail"' if passed is False else ""
            mark = {True: "pass", False: "FAIL", None: "—"}[passed]
            parts.append(
                f"<tr{cls}><td><code>{esc(r.model)}</code></td>"
                f"<td>{esc(r.split_id)}</td><td>{r.seed}</td>"
                + "".join(f"<td>{_fmt(float(r.metric_values.get(m, float('nan'))))}</td>" for m in metric_names)
                + f"<td>{mark}</td></tr>"
            )
        parts.append("</table>")
        if spec.get("biological_meaning"):
            parts.append(f"<blockquote>{esc(spec['biological_meaning'].strip())}</blockquote>")
    parts.append("</body></html>")
    return "\n".join(parts)


def build_report(results_dir: str | Path, suite: dict | None = None) -> tuple[str, list[str]]:
    """Load results, render markdown; returns ``(markdown, rejection_errors)``."""
    results, errors = load_results(results_dir)
    if errors and not results:
        raise ResultError("all result records rejected:\n" + "\n".join(errors))
    return render_markdown(results, suite), errors
