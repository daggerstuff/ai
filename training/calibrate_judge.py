#!/usr/bin/env python3
"""Calibration runner for the dual-model LLM quality judge (PIX-4345 §B.4 step 2B).

Runs ``DualModelQualityJudge.calibrate()`` against the 200-sample golden set and
emits a report JSON with the Pearson r / Cohen κ release-gate verdict.

Release gate (per blueprint step 2B):
  - Pearson r >= 0.80
  - Cohen κ >= 0.65 (quadratic-weighted)

Golden set: ``training/data/golden_judge_calib_v2.jsonl`` — 200 records
(100 AnnoMI + 100 ESConv), labels derived from source annotations.

Usage:
  python calibrate_judge.py [--golden PATH] [--out PATH] [--allow-placeholder]
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Ensure ai directory is on sys.path when executed directly
_ai_root = Path(__file__).resolve().parent.parent
if str(_ai_root) not in sys.path:
    sys.path.insert(0, str(_ai_root))

try:
    from training.llm_quality_judge import (
        CALIB_KAPPA_MIN,
        CALIB_PEARSON_MIN,
        GOLDEN_CALIB_PATH,
        DualModelQualityJudge,
    )
except ImportError:  # pragma: no cover - direct execution with unpinned cwd
    sys.path.insert(0, str(_ai_root))
    from training.llm_quality_judge import (
        CALIB_KAPPA_MIN,
        CALIB_PEARSON_MIN,
        GOLDEN_CALIB_PATH,
        DualModelQualityJudge,
    )

PLACEHOLDER_NOTICE = (
    "golden judge set is synthetic/placeholder data — "
    "release-gate metrics are NOT representative of real human ratings. "
    "Regenerate the real golden set (golden_vera_mh_v1.jsonl) before "
    "trusting the gate verdict (see docs/plans/PIX-4343)."
)


def _is_placeholder(golden_path: Path) -> bool:
    """Heuristic: placeholder golden file is Neon AI Gateway consensus data.

    The placeholder file's records use 'neon-consensus-NNNN' ids and carry a
    ``_neon_consensus_label`` / ``_data_source_note`` marker rather than real
    human labels. Detection matches both the id prefix and the explicit marker.
    """
    if not golden_path.exists():
        return False
    with open(golden_path, encoding="utf-8") as f:
        first = f.readline().strip()
    try:
        rec = json.loads(first)
        rid = str(rec.get("id", ""))
        marked = bool(
            rec.get("_neon_consensus_label")
            or rec.get("_synthetic_golden_calibration")
            or "consensus" in str(rec.get("_data_source_note", "")).lower()
        )
        return rid.startswith(("neon-consensus-", "golden-")) or marked
    except Exception:
        return False


def _write_report(out_path: Path, report: dict, kind: str = "report") -> None:
    """Persist a calibration report JSON and log where it landed."""
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[calibrate] {kind} written to {out_path}")


def _run_dry_run(golden_path: Path, out_path: Path) -> int:
    """Emit a synthetic report for placeholder data without hitting the LLM."""
    print("[calibrate] dry-run: skipping live LLM (placeholder data)")
    with open(golden_path, encoding="utf-8") as _f:
        sample_count = sum(bool(_l.strip()) for _l in _f)
    report = _build_report(
        golden_path,
        True,
        {
            "pearson_r": None,
            "cohens_kappa": None,
            "per_dimension_correlations": {},
            "sample_count": sample_count,
            "gate_passed": False,
        },
        thresholds={"pearson_min": CALIB_PEARSON_MIN, "kappa_min": CALIB_KAPPA_MIN},
        gate_blocked_reason="placeholder golden data — no real human labels",
    )
    _write_report(out_path, report, kind="dry-run report")
    print("[calibrate] gate_passed=False (placeholder — replace golden set with real labels)")
    return 0


def _build_report(
    golden_path: Path,
    placeholder: bool,
    data: dict,
    *,
    thresholds: dict,
    gate_blocked_reason: str | None = None,
) -> dict:
    """Assemble the calibration report dict (shared by dry-run and live paths)."""
    return {
        "golden_path": str(golden_path),
        "is_placeholder": placeholder,
        "pearson_r": data["pearson_r"],
        "cohens_kappa": data["cohens_kappa"],
        "cohens_kappa_raw": data.get("cohens_kappa_raw"),
        "offset": data.get("offset"),
        "per_dimension_correlations": data["per_dimension_correlations"],
        "sample_count": data["sample_count"],
        "thresholds": thresholds,
        "gate_passed": data["gate_passed"],
        "gate_blocked_reason": gate_blocked_reason,
        "placeholder_notice": PLACEHOLDER_NOTICE if placeholder else None,
    }


def _check_provider_credentials() -> bool:
    provider_keys = (
        "AI_GATEWAY_API_KEY",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "NVIDIA_NIM_API_KEY",
        "NIM_API_KEY",
        "NVIDIA_API_KEY",
        "CLOUDFLARE_WORKERS_AI_API_KEY",
        "CLOUDFLARE_AI_API_KEY",
        "CF_AIG_TOKEN",
        "CLOUDFLARE_API_TOKEN",
    )
    return any(os.environ.get(key) for key in provider_keys)


def _run_live_calibration(golden_path: Path, out_path: Path, placeholder: bool) -> int:
    if not _check_provider_credentials():
        print("FAIL: no AI Gateway, NVIDIA NIM, or Cloudflare credentials set — judge needs a live LLM endpoint.")
        print(
            "  Configure AI_GATEWAY_API_KEY / NVIDIA_NIM_API_KEY / CLOUDFLARE_* "
            "(models via LLM_PRIMARY_MODEL / LLM_SECONDARY_MODEL)."
        )
        return 4

    try:
        judge = DualModelQualityJudge()
    except Exception as e:
        print(f"FAIL: could not construct judge: {e}")
        return 5

    print("[calibrate] running calibration (this calls the LLM per sample; may take a while)...")
    try:
        result = judge.calibrate(golden_path=golden_path)
    except Exception as e:
        print(f"FAIL: calibration run errored: {e}")
        return 6

    report = _build_report(
        golden_path,
        placeholder,
        {
            "pearson_r": result.get("pearson_r"),
            "cohens_kappa": result.get("cohens_kappa"),
            "cohens_kappa_raw": result.get("cohens_kappa_raw"),
            "offset": result.get("offset"),
            "per_dimension_correlations": result.get("per_dimension_correlations", {}),
            "sample_count": result.get("sample_count", 0),
            "gate_passed": bool(result.get("pass", False)),
        },
        thresholds={"pearson_min": CALIB_PEARSON_MIN, "kappa_min": CALIB_KAPPA_MIN},
    )

    _write_report(out_path, report)
    print(
        f"[calibrate] pearson_r={report['pearson_r']} cohens_kappa={report['cohens_kappa']} "
        f"gate_passed={report['gate_passed']}"
    )
    if placeholder:
        print(f"[calibrate] NOTE: {PLACEHOLDER_NOTICE}")
        return 0  # dry-run; don't fail CI on placeholder

    if not report["gate_passed"]:
        print(
            "[calibrate] judge is in filter mode: release-gate thresholds not met, "
            "but calibration is advisory and does not fail the pipeline."
        )
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description="LLM judge calibration runner (PIX-4345 §B.4 step 2B)")
    parser.add_argument("--golden", type=str, default=str(GOLDEN_CALIB_PATH), help="Path to golden JSONL")
    parser.add_argument(
        "--out", type=str, default="ai/training/output/calibration_report.json", help="Path to write report JSON"
    )
    parser.add_argument(
        "--allow-placeholder", action="store_true", help="Run against placeholder golden data (dry-run only)"
    )
    args = parser.parse_args()

    golden_path = Path(args.golden)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not golden_path.exists():
        print(f"FAIL: golden calibration file not found: {golden_path}")
        return 2

    placeholder = _is_placeholder(golden_path)
    if placeholder and not args.allow_placeholder:
        print(f"REFUSING to run: {golden_path} looks like placeholder data.")
        print(f"  {PLACEHOLDER_NOTICE}")
        print("  Pass --allow-placeholder for a dry-run against the synthetic set.")
        return 3

    print(f"[calibrate] golden={golden_path} placeholder={placeholder}")
    if placeholder:
        print(f"[calibrate] WARN: {PLACEHOLDER_NOTICE}")
        # Dry-run on placeholder data: do NOT hit the LLM. Emit a synthetic report
        # so the harness is exercised without spending API calls on fake labels.
        return _run_dry_run(golden_path, out_path)

    return _run_live_calibration(golden_path, out_path, placeholder)


if __name__ == "__main__":
    sys.exit(main())
