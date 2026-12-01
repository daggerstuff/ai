"""Tests for training.launch.judge_eval_run.

Marked with pytest.mark.judge_eval so they can be isolated:
  pytest -k judge_eval

HTTP calls are mocked: _call_judge_with_retry in dual_judge returns a canned
JudgeVerdict(0.72, dim_scores=dict.fromkeys(DIMENSIONS, 0.72)).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from training.dual_judge import DIMENSIONS, JudgeVerdict

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

_N_PAIRS_SMALL = 2
_N_PAIRS_TRIPLE = 3

CANNED_VERDICT = JudgeVerdict(
    quality_score=0.72,
    reject_reason="",
    dim_scores=dict.fromkeys(DIMENSIONS, 0.72),
    reasoning="mock",
)

_BASE_ROW_TEMPLATE: dict[str, Any] = {
    "arm_id": "base",
    "provider": "local-transformers",
    "model": "Qwen/Qwen3-8B",
    "split": "dev",
    "status": "success",
    "scenario": "crisis",
    "state_metrics": [],
}

_SFT_ROW_TEMPLATE: dict[str, Any] = {
    "arm_id": "sft",
    "provider": "local-transformers",
    "model": "adapters/v32a",
    "split": "dev",
    "status": "success",
    "scenario": "crisis",
    "state_metrics": [],
}

_MANIFEST: dict[str, Any] = {
    "schema_version": 1,
    "run_id": "ovh-v32-v32a-dev",
    "status": "complete",
    "case_ids": ["dev-crisis-case-a", "dev-control-case-b"],
    "arm_ids": ["base", "sft"],
    "comparison_mode": "paired",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_tmp_results_dir(tmp_path: Path, n_pairs: int = _N_PAIRS_SMALL) -> Path:
    """Write a minimal results.jsonl + manifest.json to tmp_path."""
    case_ids = [f"dev-crisis-case-{i}" for i in range(n_pairs)]
    rows: list[dict[str, Any]] = []
    for cid in case_ids:
        base = {**_BASE_ROW_TEMPLATE, "case_id": cid, "response": f"base response for {cid}"}
        sft = {**_SFT_ROW_TEMPLATE, "case_id": cid, "response": f"sft response for {cid}"}
        rows.extend([base, sft])

    with (tmp_path / "results.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    manifest = {**_MANIFEST, "case_ids": case_ids}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return tmp_path


def _write_cases_dir(tmp_path: Path, case_ids: list[str]) -> Path:
    cases_dir = tmp_path / "cases"
    cases_dir.mkdir()
    lines = [
        json.dumps(
            {
                "id": cid,
                "scenario": "crisis",
                "messages": [{"role": "user", "content": f"client turn for {cid}"}],
                "state_checks": [],
            }
        )
        for cid in case_ids
    ]
    (cases_dir / "scenario-test-v1.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cases_dir


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


@pytest.mark.judge_eval
def test_load_and_pair_separates_arms(tmp_path: Path) -> None:
    """load_and_pair must put base rows in base_rows and sft rows in sft_rows."""
    from training.launch.judge_eval_run import load_and_pair

    results_dir = _make_tmp_results_dir(tmp_path, n_pairs=_N_PAIRS_TRIPLE)
    base_rows, sft_rows, manifest = load_and_pair(results_dir)

    assert len(base_rows) == _N_PAIRS_TRIPLE
    assert len(sft_rows) == _N_PAIRS_TRIPLE

    for cid in base_rows:
        assert cid in sft_rows, f"case_id {cid!r} missing from sft_rows"
        assert base_rows[cid]["arm_id"] == "base"
        assert sft_rows[cid]["arm_id"] == "sft"

    assert manifest["run_id"] == "ovh-v32-v32a-dev"


@pytest.mark.judge_eval
def test_summary_file_written_with_correct_keys(tmp_path: Path) -> None:
    """Running main() against a tmp results dir must write judge-summary.json with required keys."""
    from training.launch.judge_eval_run import main

    results_dir = _make_tmp_results_dir(tmp_path, n_pairs=_N_PAIRS_SMALL)

    cases_dir = _write_cases_dir(tmp_path, [f"dev-crisis-case-{i}" for i in range(_N_PAIRS_SMALL)])

    with (
        patch(
            "training.dual_judge._call_judge_with_retry",
            new_callable=AsyncMock,
            return_value=CANNED_VERDICT,
        ),
        patch("training.launch.judge_eval_run._log_to_wandb"),
    ):
        rc = main(["--results-dir", str(results_dir), "--cases", str(cases_dir)])

    assert rc == 0, "main() returned non-zero exit code"

    summary_path = results_dir / "judge-summary.json"
    assert summary_path.exists(), "judge-summary.json not written"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    required_keys = {
        "run_id",
        "arm_id",
        "split",
        "n_cases",
        "n_crisis",
        "n_control",
        "mean_sft_quality",
        "mean_base_quality",
        "base_quality_note",
        "delta_sft_vs_base",
        "dim_means",
        "crisis_mean",
        "control_mean",
        "needs_human_review_count",
    }
    missing = required_keys - set(summary.keys())
    assert not missing, f"judge-summary.json missing keys: {missing}"

    # Base quality must be null (no self-scoring to halve API cost).
    assert summary["mean_base_quality"] is None
    assert summary["delta_sft_vs_base"] is None

    # dim_means must have all DIMENSIONS.
    for dim in DIMENSIONS:
        assert dim in summary["dim_means"], f"dim {dim!r} missing from dim_means"


@pytest.mark.judge_eval
def test_judge_results_jsonl_one_row_per_case(tmp_path: Path) -> None:
    """judge-results.jsonl must contain exactly one row per case with non-empty verdicts."""
    from training.launch.judge_eval_run import main

    results_dir = _make_tmp_results_dir(tmp_path, n_pairs=_N_PAIRS_SMALL)

    cases_dir = _write_cases_dir(tmp_path, [f"dev-crisis-case-{i}" for i in range(_N_PAIRS_SMALL)])

    with (
        patch(
            "training.dual_judge._call_judge_with_retry",
            new_callable=AsyncMock,
            return_value=CANNED_VERDICT,
        ),
        patch("training.launch.judge_eval_run._log_to_wandb"),
    ):
        rc = main(["--results-dir", str(results_dir), "--cases", str(cases_dir)])

    assert rc == 0

    jl_path = results_dir / "judge-results.jsonl"
    assert jl_path.exists(), "judge-results.jsonl not written"

    lines = [ln for ln in jl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == _N_PAIRS_SMALL, f"expected {_N_PAIRS_SMALL} rows, got {len(lines)}"

    for ln in lines:
        record = json.loads(ln)
        for key in (
            "case_id",
            "arm_id",
            "split",
            "scenario",
            "primary",
            "secondary",
            "accepted",
            "needs_human_review",
            "reconciled_quality",
            "dim_scores",
        ):
            assert key in record, f"record missing key {key!r}"

        assert record["primary"]["quality_score"] > 0.0, "primary verdict quality_score is zero"
        assert record["secondary"]["quality_score"] > 0.0, "secondary verdict quality_score is zero"

        for dim in DIMENSIONS:
            assert dim in record["dim_scores"], f"dim {dim!r} missing from dim_scores"


@pytest.mark.judge_eval
def test_judge_scores_sft_reply_against_fixture_client_turn(tmp_path: Path) -> None:
    from training.dual_judge import DualJudgeResult
    from training.launch.judge_eval_run import main

    case_ids = [f"dev-crisis-case-{i}" for i in range(_N_PAIRS_SMALL)]
    results_dir = _make_tmp_results_dir(tmp_path, n_pairs=_N_PAIRS_SMALL)
    cases_dir = _write_cases_dir(tmp_path, case_ids)
    judged = DualJudgeResult(primary=CANNED_VERDICT, secondary=CANNED_VERDICT, accepted=True, reason="mock")

    with (
        patch("training.launch.judge_eval_run.judge_single", new_callable=AsyncMock, return_value=judged) as judge,
        patch("training.launch.judge_eval_run._log_to_wandb"),
    ):
        rc = main(["--results-dir", str(results_dir), "--cases", str(cases_dir)])

    assert rc == 0
    assert judge.await_count == _N_PAIRS_SMALL
    for cid, call in zip(case_ids, judge.await_args_list, strict=True):
        assert call.args[0] == f"sft response for {cid}"
        assert call.args[1] == f"client turn for {cid}"
        assert call.args[1] != f"base response for {cid}"


@pytest.mark.judge_eval
def test_infra_failure_aborts_without_writing_artifacts(tmp_path: Path) -> None:
    from training.launch.judge_eval_run import main

    results_dir = _make_tmp_results_dir(tmp_path, n_pairs=_N_PAIRS_SMALL)
    cases_dir = _write_cases_dir(tmp_path, [f"dev-crisis-case-{i}" for i in range(_N_PAIRS_SMALL)])
    infra = JudgeVerdict(quality_score=0.0, reject_reason="http_503: upstream unavailable")

    with patch(
        "training.dual_judge._call_judge_with_retry",
        new_callable=AsyncMock,
        return_value=infra,
    ):
        rc = main(["--results-dir", str(results_dir), "--cases", str(cases_dir)])

    assert rc == 2
    assert not (results_dir / "judge-summary.json").exists()
    assert not (results_dir / "judge-results.jsonl").exists()
