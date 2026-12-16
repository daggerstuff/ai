"""Backend clients: OVH AI Jobs, W&B, and R2 result storage.

Read-only helpers the MCP tools call to observe backend state: list jobs, fetch
logs, read run metrics, and summarise eval results. They return plain dicts so
the tools stay thin and testable without live credentials, and they raise
rather than returning fake data when a backend is unconfigured. Writes to a
backend go through ``runner.py``, not here.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
from dataclasses import dataclass
from typing import Any, cast

import wandb

from training.control_plane.config import IMPORT_ACTOR, Settings
from training.launch import r2_sync


def _run(cmd: list[str], *, timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)


# ---------------------------------------------------------------- OVH / ovhai


def ovhai_configured(settings: Settings) -> bool:
    return settings.ovhai_available


def ovhai_list_jobs(settings: Settings, *, limit: int = 50) -> list[dict[str, Any]]:
    """Recent ovhai jobs, newest first. Returns [] when the CLI is unusable."""
    if not ovhai_configured(settings):
        return []
    proc = _run(["ovhai", "job", "list", "--all", "-o", "json"], timeout=90)
    if proc.returncode != 0:
        raise RuntimeError(f"ovhai job list failed: {proc.stderr.strip()[:300]}")
    try:
        payload = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("ovhai job list returned non-JSON output") from exc
    items = payload if isinstance(payload, list) else payload.get("jobs", [])
    return items[:limit]


def ovhai_job_detail(job_id: str) -> dict[str, Any] | None:
    proc = _run(["ovhai", "job", "get", job_id, "-o", "json"], timeout=60)
    if proc.returncode != 0:
        return None
    try:
        return cast("dict[str, Any]", json.loads(proc.stdout))
    except json.JSONDecodeError:
        return None


def ovhai_job_logs(job_id: str, *, tail: int = 200) -> str:
    proc = _run(["ovhai", "job", "logs", job_id], timeout=60)
    if proc.returncode != 0:
        return f"<log fetch failed: {proc.stderr.strip()[:200]}>"
    lines = proc.stdout.splitlines()
    return "\n".join(lines[-tail:])


def _ovhai_status(entry: dict[str, Any]) -> tuple[str, str]:
    """Map an ovhai job list entry to (registry status, backend state)."""
    status = entry.get("status") or {}
    state = str(status.get("state") or entry.get("state") or "UNKNOWN").upper()
    backend_state = state
    mapping = {
        "DONE": "succeeded",
        "FAILED": "failed",
        "ERROR": "failed",
        "TIMEOUT": "failed",
        "INTERRUPTED": "cancelled",
        "INTERRUPTING": "cancelled",
        "SYNC_FAILED": "failed",
        "CANCELLED": "cancelled",
        "QUEUED": "queued",
        "PENDING": "queued",
        "RUNNING": "running",
        "INITIALIZING": "running",
        "FINALIZING": "running",
    }
    return mapping.get(state, "unknown"), backend_state


def normalize_ovhai_job(entry: dict[str, Any]) -> dict[str, Any]:
    """Convert one `ovhai job list -o json` entry into a registry job dict."""
    spec = entry.get("spec") or {}
    status = entry.get("status") or {}
    job_uuid = str(entry.get("id") or "")
    registry_status, backend_state = _ovhai_status(entry)
    name = spec.get("name") or job_uuid
    kind = "eval_paired" if "eval" in name.lower() else "train_sft" if "train" in name.lower() else "other"
    duration = status.get("duration")
    return {
        "job_id": f"ovh-{job_uuid[:12]}",
        "kind": kind,
        "source": "ovhai",
        "name": name,
        "status": registry_status,
        "stage": registry_status,
        "backend_id": job_uuid,
        "backend_ids": [job_uuid],
        "backend_state": backend_state,
        "spec": {
            "image": spec.get("image"),
            "flavor": (spec.get("resources") or {}).get("flavor"),
            "gpu": (spec.get("resources") or {}).get("gpu"),
            "timeout": spec.get("timeout"),
            "command": spec.get("command"),
            "url": status.get("url"),
        },
        "artifacts": {"ovhai_url": status.get("url"), "duration": duration},
        "cost_class": "gpu-hour" if kind != "other" else None,
        "error": (status.get("info") or {}).get("message") if registry_status == "failed" else None,
    }


# ------------------------------------------------------------------- W&B


def wandb_configured(settings: Settings) -> bool:
    return bool(settings.wandb_api_key)


_STATE: dict[str, Any] = {}


def _wandb_api(settings: Settings) -> Any:
    """Lazy singleton — wandb.Api() init is slow enough to amortize."""
    api = _STATE.get("wandb_api")
    if api is None:
        os.environ.setdefault("WANDB_API_KEY", settings.wandb_api_key)
        api = wandb.Api()
        _STATE["wandb_api"] = api
    return api


def wandb_runs(settings: Settings, *, limit: int = 20) -> list[dict[str, Any]]:
    """Recent W&B runs in the configured project. Requires wandb package."""
    if not wandb_configured(settings):
        return []
    api = _wandb_api(settings)
    path = f"{settings.wandb_entity}/{settings.wandb_project}"
    runs = api.runs(path, per_page=min(max(limit, 1), 50))
    out = []
    for run in itertools.islice(runs, limit):
        out.append(
            {
                "id": run.id,
                "name": run.name,
                "state": run.state,
                "created_at": str(run.created_at),
                "url": run.url,
                "tags": list(run.tags or []),
                "summary": {k: v for k, v in (run.summary or {}).items() if isinstance(v, int | float | str)},
            }
        )
    return out


def normalize_wandb_run(run: dict[str, Any]) -> dict[str, Any]:
    """Convert one ``wandb_runs`` entry into a registry job dict.

    Hand-launched W&B runs have no plan/spec hash — they are imported as
    provenance rows so ``list_jobs`` and provenance lookups see them.
    """
    state = str(run.get("state") or "unknown").lower()
    status = {
        "finished": "succeeded",
        "crashed": "failed",
        "failed": "failed",
        "killed": "cancelled",
        "running": "running",
        "pending": "queued",
    }.get(state, "unknown")
    run_id = str(run.get("id") or "")
    return {
        "job_id": f"wandb-{run_id}",
        "kind": "train_sft",
        "source": "wandb",
        "name": run.get("name") or run_id,
        "status": status,
        "stage": status,
        "backend_id": run_id,
        "backend_ids": [run_id],
        "backend_state": state,
        "spec": {"url": run.get("url"), "tags": run.get("tags") or []},
        "artifacts": {"wandb_url": run.get("url")},
        "cost_class": "gpu-day",
        "requested_by": IMPORT_ACTOR,
        "error": None,
    }


def wandb_run_metrics(settings: Settings, run_id: str, *, max_points: int = 50) -> dict[str, Any]:
    """Metric summary for one W&B run: last values per key + sample history."""
    if not wandb_configured(settings):
        return {"error": "wandb_not_configured"}
    api = _wandb_api(settings)
    path = f"{settings.wandb_entity}/{settings.wandb_project}/{run_id}"
    try:
        run = api.run(path)
    except Exception as exc:  # wandb raises CommError/KeyError variants
        return {"error": f"run_not_found: {type(exc).__name__}"}
    summary = {k: v for k, v in (run.summary or {}).items() if isinstance(v, int | float | str)}
    history = run.history(samples=max_points, pandas=False)
    keys = [k for k in summary if isinstance(summary[k], int | float)][:20]
    series = {k: [row.get(k) for row in history[-max_points:]] for k in keys}
    return {
        "run_id": run_id,
        "name": run.name,
        "state": run.state,
        "url": run.url,
        "summary": summary,
        "history": series,
    }


# --------------------------------------------------------------------- R2


def r2_configured(settings: Settings) -> bool:
    return settings.r2_configured


def _r2_env_file(settings: Settings) -> None:
    """Point r2_sync at the merged env by materializing the needed keys."""
    for name in ("R2_ACCESS_KEY_ID", "R2_SECRET_ACCESS_KEY", "R2_ENDPOINT", "R2_BUCKET"):
        if settings.env.get(name):
            os.environ.setdefault(name, settings.env[name])


MIN_TAG_PARTS = 3
RESULT_PREVIEW_ROWS = 5


def r2_list_eval_tags(settings: Settings) -> list[str]:
    """Eval result tags present under ``evals/`` in the training bucket."""
    if not r2_configured(settings):
        return []
    _r2_env_file(settings)
    s3 = r2_sync.client()
    bucket = r2_sync.credentials()[r2_sync.DEFAULT_BUCKET_ENV]
    tags: set[str] = set()
    for entry in r2_sync.list_prefix(bucket=bucket, prefix="evals/", s3_client=s3):
        parts = entry["key"].split("/")
        if len(parts) >= MIN_TAG_PARTS:
            tags.add(parts[1])
    return sorted(tags)


def _row_passed(row: dict[str, Any]) -> bool | None:
    """Return whether one results row passed, or None when it carries no grade.

    Real ``results.jsonl`` rows have no top-level ``passed`` field: the graded
    signal lives in ``state_metrics``, a list of
    ``{"type", "passed", "validity"}`` checks. A case counts as passed only when
    it has at least one check and every check passed — the "any check passed"
    reading scores 1.000 for both arms on real data and cannot gate anything.
    A top-level ``passed`` is honoured first so other result shapes still work.
    """
    passed = row.get("passed")
    if isinstance(passed, bool):
        return passed
    metrics = row.get("state_metrics")
    if not isinstance(metrics, list):
        return None
    checks = [m["passed"] for m in metrics if isinstance(m, dict) and isinstance(m.get("passed"), bool)]
    if not checks:
        return None
    return all(checks)


def _parse_results_body(body: bytes) -> dict[str, Any]:
    """Parse a results.jsonl body into preview + per-arm pass rates."""
    lines = [ln for ln in body.decode("utf-8", "replace").splitlines() if ln.strip()]
    parsed: list[dict[str, Any]] = []
    for line in lines:
        try:
            parsed.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    out: dict[str, Any] = {
        "results_preview": parsed[:RESULT_PREVIEW_ROWS],
        "results_rows": len(parsed),
    }
    by_arm: dict[str, dict[str, int]] = {}
    # A resumed run appends retried cases to the same file, and the harness's
    # own reader (_read_completed) is last-record-wins: counting the superseded
    # error rows too would depress the rate the retry actually earned.
    keyed: dict[tuple[Any, str], dict[str, Any]] = {}
    unkeyed: list[dict[str, Any]] = []
    for row in parsed:
        case_id = row.get("case_id")
        if case_id is None:
            unkeyed.append(row)
            continue
        try:
            keyed[(case_id, str(row.get("arm_id", "unknown")))] = row
        except TypeError:
            # An unhashable id cannot be deduplicated; count the row as-is.
            unkeyed.append(row)
    counted_rows = [*keyed.values(), *unkeyed]
    graded = any(_row_passed(row) is not None for row in counted_rows)
    for row in counted_rows:
        # Every row counts in its arm's total, graded or not: a case that
        # produced no verdict failed its run as surely as a graded failure,
        # and skipping those rows let 10 passes out of 50 attempts read as a
        # perfect rate. rescore_eval_run counts an ungradeable check as
        # failed for the same reason.
        arm = str(row.get("arm_id", "unknown"))
        slot = by_arm.setdefault(arm, {"total": 0, "passed": 0})
        slot["total"] += 1
        if _row_passed(row) is True:
            slot["passed"] += 1
    if graded and by_arm:
        rates = {arm: (s["passed"] / s["total"] if s["total"] else 0.0) for arm, s in by_arm.items()}
        out["arm_pass_rates"] = {
            arm: {"passed": by_arm[arm]["passed"], "total": by_arm[arm]["total"], "rate": rates[arm]} for arm in by_arm
        }
        if "base" in rates and "sft" in rates:
            out["delta_sft_minus_base"] = rates["sft"] - rates["base"]
    else:
        # An all-ungradeable file must not read as a valid zero-rate arm: with
        # zero thresholds that is a promotion. No graded row means no rates.
        out["arm_pass_rates"] = None
        out["note"] = (
            "no results rows in results.jsonl"
            if not parsed
            else "no graded rows in results.jsonl (errors and raw outputs only)"
        )
    return out


def r2_eval_summary(settings: Settings, tag: str) -> dict[str, Any]:
    """Fetch manifest.json + first results.jsonl rows for each run under a tag."""
    if not r2_configured(settings):
        return {"error": "r2_not_configured"}
    _r2_env_file(settings)
    s3 = r2_sync.client()
    bucket = r2_sync.credentials()[r2_sync.DEFAULT_BUCKET_ENV]
    prefix = f"evals/{tag}/"
    entries = list(r2_sync.list_prefix(bucket=bucket, prefix=prefix, s3_client=s3))
    runs: dict[str, dict[str, Any]] = {}
    for entry in entries:
        rel = entry["key"][len(prefix) :]
        run_name, _, filename = rel.partition("/")
        if not run_name or not filename:
            continue
        slot = runs.setdefault(run_name, {"files": {}})
        slot["files"][filename] = entry["key"]
    result: dict[str, Any] = {"tag": tag, "bucket": bucket, "runs": {}}
    for run_name, slot in runs.items():
        run_out: dict[str, Any] = {"files": list(slot["files"])}
        for wanted in ("manifest.json", "results.jsonl"):
            key = slot["files"].get(wanted)
            if not key:
                continue
            obj = s3.get_object(Bucket=bucket, Key=key)
            body = obj["Body"].read()
            if wanted == "manifest.json":
                try:
                    run_out["manifest"] = json.loads(body)
                except json.JSONDecodeError:
                    run_out["manifest_raw"] = body[:2000].decode("utf-8", "replace")
            else:
                run_out.update(_parse_results_body(body))
        result["runs"][run_name] = run_out
    return result


def _blocked_verdict(reason: str, *, min_delta: float, min_pass_rate: float) -> dict[str, Any]:
    """A fail-closed verdict for a summary that is missing, errored, or empty."""
    return {
        "passed": False,
        "reasons": [reason],
        "runs": {},
        "min_delta": min_delta,
        "min_pass_rate": min_pass_rate,
    }


@dataclass(frozen=True)
class _RunVerdict:
    """One run's gate outcome, plus what the tool reports about it.

    ``reasons`` is the per-run detail; ``gate_reasons`` is what the top-level
    verdict carries for the run, which is worded for a reader of the gate
    result rather than for the run's own detail block.
    """

    passed: bool
    sft_rate: float | None
    base_rate: float | None
    delta: float | None
    reasons: tuple[str, ...]
    gate_reasons: tuple[str, ...]


def _completeness_reasons(run: dict[str, Any], rates: dict[str, Any]) -> list[str]:
    """Reasons the run's own metadata cannot vouch for it being complete.

    A truncated run must not read as a passing one: 5/5 sft passes out of a
    12-case matrix clear the thresholds while the run is incomplete. The
    manifest states completeness, and a complete run's arms carry equal sample
    sizes, so either signal failing fails the run. No manifest (or a malformed
    one) cannot vouch for the run: the row counts alone cannot distinguish a
    truncated run from a complete one, so the gate fails closed.
    """
    manifest = run.get("manifest")
    manifest_status = manifest.get("status") if isinstance(manifest, dict) else None
    problems: list[str] = []
    if manifest_status != "complete":
        problems.append(
            "run manifest missing or invalid; cannot verify completeness"
            if manifest_status is None
            else f"run manifest status is {manifest_status!r}, not complete"
        )
    sft_total = (rates.get("sft") or {}).get("total")
    base_total = (rates.get("base") or {}).get("total")
    if sft_total is not None and base_total is not None and sft_total != base_total:
        problems.append(f"arm sample sizes differ (sft={sft_total}, base={base_total}); run is incomplete")
    return problems


def _threshold_reasons(sft: float, base: float | None, *, min_delta: float, min_pass_rate: float) -> list[str]:
    """Reasons the graded arms miss the gate's thresholds."""
    problems: list[str] = []
    if sft < min_pass_rate:
        problems.append(f"sft pass rate {sft:.4f} < min {min_pass_rate:.4f}")
    if base is not None:
        delta = sft - base
        if delta < min_delta:
            problems.append(f"delta sft-base {delta:.4f} < min {min_delta:.4f}")
    elif min_delta > 0:
        problems.append("base arm missing; cannot verify delta")
    return problems


def _evaluate_run(run: dict[str, Any], *, min_delta: float, min_pass_rate: float) -> _RunVerdict:
    """Grade one run: completeness first, then the sft rate and its delta."""
    rates = run.get("arm_pass_rates")
    if not rates:
        return _RunVerdict(
            passed=False,
            sft_rate=None,
            base_rate=None,
            delta=run.get("delta_sft_minus_base"),
            reasons=("no graded results (arm_pass_rates null)",),
            gate_reasons=("no graded results",),
        )
    sft = (rates.get("sft") or {}).get("rate")
    base = (rates.get("base") or {}).get("rate")
    problems = _completeness_reasons(run, rates)
    if sft is None:
        problems.append("sft arm missing")
    else:
        problems.extend(_threshold_reasons(sft, base, min_delta=min_delta, min_pass_rate=min_pass_rate))
    return _RunVerdict(
        passed=not problems,
        sft_rate=sft,
        base_rate=base,
        delta=(sft - base) if (sft is not None and base is not None) else run.get("delta_sft_minus_base"),
        reasons=tuple(problems),
        gate_reasons=tuple(problems),
    )


def evaluate_gate(
    summary: dict[str, Any],
    *,
    min_delta: float = 0.0,
    min_pass_rate: float = 0.0,
) -> dict[str, Any]:
    """Decide whether an eval summary passes the promotion gate.

    The gate is deliberately conservative: a run passes only when the
    ``sft`` arm's pass rate is at or above ``min_pass_rate`` AND its delta
    over the ``base`` arm is at or above ``min_delta``. Missing grades,
    missing arms, and backend errors all fail closed.
    """
    reasons: list[str] = []
    per_run: dict[str, Any] = {}
    if not summary:
        return _blocked_verdict("eval summary unavailable: no data", min_delta=min_delta, min_pass_rate=min_pass_rate)
    # ``server._guard`` wraps a backend call as {"ok": ..., "result": ...}, and
    # the eval_gate tool passes that straight through. Unwrap so a successful
    # fetch is read as data instead of being reported as "no eval runs found",
    # which blocked every promotion regardless of the real results.
    inner = summary.get("result") if summary.get("ok") is True else None
    if isinstance(inner, dict):
        summary = inner
    if summary.get("error"):
        return _blocked_verdict(
            f"eval summary unavailable: {summary['error']}", min_delta=min_delta, min_pass_rate=min_pass_rate
        )
    runs = summary.get("runs") or {}
    if not runs:
        reasons.append("no eval runs found under the tag")
    for run_name, run in runs.items():
        verdict = _evaluate_run(run, min_delta=min_delta, min_pass_rate=min_pass_rate)
        per_run[run_name] = {
            "passed": verdict.passed,
            "sft_rate": verdict.sft_rate,
            "base_rate": verdict.base_rate,
            "delta": verdict.delta,
            "reasons": list(verdict.reasons),
        }
        reasons.extend(f"{run_name}: {reason}" for reason in verdict.gate_reasons)
    passed = bool(per_run) and all(v["passed"] for v in per_run.values()) and not reasons
    return {
        "passed": passed,
        "reasons": reasons,
        "runs": per_run,
        "min_delta": min_delta,
        "min_pass_rate": min_pass_rate,
    }
