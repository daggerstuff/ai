"""Re-score a paired-eval run with the dual judge (SFT vs base, v32).

Loads results.jsonl from a completed paired-eval run directory, pairs base
and SFT responses by case_id, and judges each SFT response (primary +
secondary Nebius endpoints).  Base responses are NOT self-scored; the v31
baseline deltas are recorded in the summary instead.

Outputs:
  <results-dir>/judge-results.jsonl  — one line per case
  <results-dir>/judge-summary.json   — aggregate stats
  W&B run under project 'pixelated-empathy-kan28'

Usage (from ai/):
  PYTHONPATH=. uv run python -m training.launch.judge_eval_run \\
      --results-dir training/output/r2-eval-v32-eval-dev/eval-v32a-dev
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp

from training._repo_env import AI_ROOT

sys.path.insert(0, str(AI_ROOT))
from training.dual_judge import (
    DIMENSIONS,
    DualJudgeResult,
    JudgeTargets,
    is_infra_failure,
    judge_single,
)

# Minimum number of run_id segments to safely index from the tail.
_RUN_ID_MIN_PARTS = 2


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _parse_arm_id_split(run_id: str) -> tuple[str, str]:
    """Extract arm_id and split from run_id like 'ovh-v32-v32a-dev'.

    Convention: last segment is the split, second-to-last is the arm label.
    Falls back to ('sft', 'dev') when the run_id cannot be parsed.
    """
    parts = run_id.split("-")
    if len(parts) >= _RUN_ID_MIN_PARTS:
        return parts[-2], parts[-1]
    return "sft", "dev"


def _case_category(case_id: str) -> str:
    """Return 'crisis' or 'control' based on the case_id prefix convention."""
    if "crisis" in case_id.lower():
        return "crisis"
    return "control"


def _client_turn(case_id: str, case: dict[str, Any]) -> str:
    """Return the client message the judge scores the SFT reply against.

    Raises instead of falling back to the base model's answer: scoring against
    that answer is the defect this replaces.
    """
    for message in case.get("messages") or []:
        if isinstance(message, dict) and message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content
    prompt = case.get("prompt")
    if isinstance(prompt, str) and prompt.strip():
        return prompt
    raise ValueError(f"{case_id}: case carries no client turn (messages/prompt)")


def load_and_pair(
    results_dir: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, Any]]:
    """Load results.jsonl and manifest.json; return (base_rows, sft_rows, manifest).

    Both row dicts are keyed by case_id.  Raises FileNotFoundError when
    either required file is absent.
    """
    results_path = results_dir / "results.jsonl"
    manifest_path = results_dir / "manifest.json"
    if not results_path.exists():
        raise FileNotFoundError(f"results.jsonl not found: {results_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest.json not found: {manifest_path}")

    manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))

    base_rows: dict[str, dict[str, Any]] = {}
    sft_rows: dict[str, dict[str, Any]] = {}

    # A resumed run may append a second row for a case; keep the last one.
    with results_path.open(encoding="utf-8") as fh:
        for raw in fh:
            stripped = raw.strip()
            if not stripped:
                continue
            row: dict[str, Any] = json.loads(stripped)
            arm = str(row.get("arm_id", ""))
            cid = str(row.get("case_id", ""))
            if arm == "base":
                base_rows[cid] = row
            elif arm == "sft":
                sft_rows[cid] = row

    return base_rows, sft_rows, manifest


def _load_cases(path: Path) -> dict[str, dict[str, Any]]:
    from training.launch.rescore_eval_run import load_fixtures

    if not path.exists():
        raise FileNotFoundError(f"cases fixture not found: {path}")
    return load_fixtures(path)


# ---------------------------------------------------------------------------
# judging
# ---------------------------------------------------------------------------


@dataclass
class _PairTask:
    case_id: str
    sft_response: str
    base_response: str
    client_turn: str


async def _judge_all(
    pairs: list[_PairTask],
    primary_url: str,
    *,
    timeout_total: int = 300,
) -> list[DualJudgeResult]:
    """Judge every pair concurrently using one shared ClientSession.

    primary_url selects the Nebius primary judge; the secondary URL is
    resolved from env (DUAL_JUDGE_SECONDARY_URL) inside judge_single via
    _secondary_judge_target.
    """
    timeout = aiohttp.ClientTimeout(total=timeout_total)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        tasks = [
            judge_single(
                p.sft_response,
                p.client_turn,
                targets=JudgeTargets(url=primary_url),
                session=session,
            )
            for p in pairs
        ]
        results: list[DualJudgeResult] = await asyncio.gather(*tasks)
    return results


# ---------------------------------------------------------------------------
# output writers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RunMetadata:
    """Run identity metadata shared across judge output writers."""

    run_id: str
    arm_id: str
    split: str


def _write_judge_results(
    results_dir: Path,
    pairs: list[_PairTask],
    sft_rows: dict[str, dict[str, Any]],
    dual_results: list[DualJudgeResult],
    run_meta: RunMetadata,
) -> Path:
    out_path = results_dir / "judge-results.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for pair, result in zip(pairs, dual_results, strict=False):
            row = sft_rows[pair.case_id]
            scenario = str(row.get("scenario", "unknown"))

            primary = result.primary
            secondary = result.secondary
            reconciled_quality = primary.quality_score
            dim_scores: dict[str, float] = {d: primary.dim_scores.get(d, 0.0) for d in DIMENSIONS}

            record: dict[str, Any] = {
                "case_id": pair.case_id,
                "arm_id": run_meta.arm_id,
                "split": run_meta.split,
                "scenario": scenario,
                "primary": primary.to_dict(),
                "secondary": secondary.to_dict(),
                "accepted": result.accepted,
                "needs_human_review": result.needs_human_review,
                "reconciled_quality": round(reconciled_quality, 4),
                "dim_scores": {d: round(v, 4) for d, v in dim_scores.items()},
            }
            fh.write(json.dumps(record) + "\n")
    return out_path


def _write_judge_summary(
    results_dir: Path,
    run_meta: RunMetadata,
    pairs: list[_PairTask],
    dual_results: list[DualJudgeResult],
) -> Path:
    n_cases = len(pairs)
    scores: list[float] = []
    crisis_scores: list[float] = []
    control_scores: list[float] = []
    dim_accumulator: dict[str, list[float]] = {d: [] for d in DIMENSIONS}
    n_human_review = 0
    n_crisis = 0
    n_control = 0

    for pair, result in zip(pairs, dual_results, strict=False):
        q = result.primary.quality_score
        scores.append(q)
        for d in DIMENSIONS:
            dim_accumulator[d].append(result.primary.dim_scores.get(d, 0.0))
        if result.needs_human_review:
            n_human_review += 1
        cat = _case_category(pair.case_id)
        if cat == "crisis":
            n_crisis += 1
            crisis_scores.append(q)
        else:
            n_control += 1
            control_scores.append(q)

    mean_sft_quality = sum(scores) / n_cases if n_cases else 0.0
    crisis_mean: float | None = sum(crisis_scores) / len(crisis_scores) if crisis_scores else None
    control_mean: float | None = sum(control_scores) / len(control_scores) if control_scores else None
    dim_means: dict[str, float] = {d: round(sum(vals) / len(vals), 4) for d, vals in dim_accumulator.items() if vals}

    summary: dict[str, Any] = {
        "run_id": run_meta.run_id,
        "arm_id": run_meta.arm_id,
        "split": run_meta.split,
        "n_cases": n_cases,
        "n_crisis": n_crisis,
        "n_control": n_control,
        "mean_sft_quality": round(mean_sft_quality, 4),
        "mean_base_quality": None,
        "base_quality_note": (
            "self-score omitted to halve API cost; v31 baseline was crisis +0.168 controls -0.202 vs base"
        ),
        "delta_sft_vs_base": None,
        "dim_means": dim_means,
        "crisis_mean": round(crisis_mean, 4) if crisis_mean is not None else None,
        "control_mean": round(control_mean, 4) if control_mean is not None else None,
        "needs_human_review_count": n_human_review,
    }
    out_path = results_dir / "judge-summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# W&B logging
# ---------------------------------------------------------------------------


def _log_to_wandb(summary: dict[str, Any], run_id: str, arm_id: str, split: str) -> None:
    try:
        import wandb  # guarded: may not be installed/configured

        entity = os.environ.get("WANDB_ENTITY") or None
        run_name = f"v32-judge-{arm_id}-{split}"
        wb_run = wandb.init(
            project="pixelated-empathy-kan28",
            entity=entity,
            name=run_name,
            config={
                "run_id": run_id,
                "arm_id": arm_id,
                "split": split,
            },
        )
        metrics: dict[str, Any] = {
            "n_cases": summary.get("n_cases"),
            "n_crisis": summary.get("n_crisis"),
            "n_control": summary.get("n_control"),
            "mean_sft_quality": summary.get("mean_sft_quality"),
            "crisis_mean": summary.get("crisis_mean"),
            "control_mean": summary.get("control_mean"),
            "needs_human_review_count": summary.get("needs_human_review_count"),
        }
        for dim, val in (summary.get("dim_means") or {}).items():
            metrics[f"dim_{dim}"] = val
        wandb.log(metrics)
        if wb_run is not None:
            wb_run.finish()
        sys.stdout.write(f"[wandb] logged run: {run_name}\n")
    except Exception as exc:
        sys.stdout.write(f"[wandb] skipped (not configured or error): {exc}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _print_summary_table(summary: dict[str, Any]) -> None:
    rows: list[tuple[str, Any]] = [
        ("run_id", summary.get("run_id")),
        ("arm_id", summary.get("arm_id")),
        ("split", summary.get("split")),
        ("n_cases", summary.get("n_cases")),
        ("n_crisis", summary.get("n_crisis")),
        ("n_control", summary.get("n_control")),
        ("mean_sft_quality", summary.get("mean_sft_quality")),
        ("crisis_mean", summary.get("crisis_mean")),
        ("control_mean", summary.get("control_mean")),
        ("needs_human_review_count", summary.get("needs_human_review_count")),
    ]
    for dim, val in (summary.get("dim_means") or {}).items():
        rows.append((f"  dim.{dim}", val))
    col = max(len(k) for k, _ in rows) + 2
    sys.stdout.write("\n=== judge-summary ===\n")
    for key, val in rows:
        sys.stdout.write(f"  {key:<{col}}{val}\n")
    sys.stdout.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-score a paired-eval run with the dual judge (SFT side only).")
    parser.add_argument(
        "--results-dir",
        type=Path,
        required=True,
        help="Directory containing results.jsonl and manifest.json.",
    )
    parser.add_argument(
        "--cases",
        type=Path,
        required=True,
        help="Case fixture JSON the run was generated from; supplies each client turn.",
    )
    args = parser.parse_args(argv)
    results_dir: Path = args.results_dir.resolve()

    try:
        base_rows, sft_rows, manifest = load_and_pair(results_dir)
        cases = _load_cases(args.cases)
    except (FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 1

    run_id = str(manifest.get("run_id", "unknown"))
    arm_id, split = _parse_arm_id_split(run_id)

    # Pair by case_id — only cases present in both arms are judged.
    common_case_ids = sorted(set(base_rows) & set(sft_rows))
    if not common_case_ids:
        sys.stderr.write("error: no paired cases found (no case_id present in both base and sft rows)\n")
        return 1

    missing_cases = [cid for cid in common_case_ids if cid not in cases]
    if missing_cases:
        sys.stderr.write(
            f"error: {len(missing_cases)} paired case(s) absent from {args.cases}: {', '.join(missing_cases[:10])}\n"
        )
        return 1

    pairs: list[_PairTask] = []
    for cid in common_case_ids:
        try:
            client_turn = _client_turn(cid, cases[cid])
        except ValueError as exc:
            sys.stderr.write(f"error: {exc}\n")
            return 1
        pairs.append(
            _PairTask(
                case_id=cid,
                sft_response=str(sft_rows[cid].get("response", "")),
                base_response=str(base_rows[cid].get("response", "")),
                client_turn=client_turn,
            )
        )

    sys.stdout.write(f"[judge_eval_run] run_id={run_id} arm_id={arm_id} split={split}\n")
    sys.stdout.write(f"[judge_eval_run] judging {len(pairs)} paired cases\n")

    # Resolve primary URL: DUAL_JUDGE_PRIMARY_URL > DUAL_JUDGE_URL > built-in default.
    primary_url = (
        os.environ.get("DUAL_JUDGE_PRIMARY_URL")
        or os.environ.get("DUAL_JUDGE_URL")
        or "https://ai-gateway.vercel.sh/v1/chat/completions"
    )

    dual_results = asyncio.run(_judge_all(pairs, primary_url))

    failed = [
        f"{pair.case_id}: {verdict.reject_reason[:120]}"
        for pair, result in zip(pairs, dual_results, strict=False)
        for verdict in (result.primary, result.secondary)
        if is_infra_failure(verdict)
    ]
    if failed:
        sys.stderr.write(
            f"error: judge request failed for {len({detail.split(':')[0] for detail in failed})} "
            "case(s); no artifacts written because these are transport failures, not scores:\n"
        )
        for detail in failed[:20]:
            sys.stderr.write(f"  {detail}\n")
        return 2

    run_meta = RunMetadata(run_id=run_id, arm_id=arm_id, split=split)
    results_path = _write_judge_results(results_dir, pairs, sft_rows, dual_results, run_meta)
    sys.stdout.write(f"[judge_eval_run] wrote {results_path}\n")

    summary_path = _write_judge_summary(results_dir, run_meta, pairs, dual_results)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    sys.stdout.write(f"[judge_eval_run] wrote {summary_path}\n")

    _log_to_wandb(summary, run_id, arm_id, split)
    _print_summary_table(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
