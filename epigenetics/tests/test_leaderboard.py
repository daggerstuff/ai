"""Tests for benchmark result records, leaderboard rendering, and CLI (PIX-5239)."""

import json

import pytest

from epigenetics.benchmark.report import build_report, load_task_suite, render_html, render_markdown
from epigenetics.benchmark.results import (
    BenchmarkResult,
    ResultError,
    load_results,
    manifest_hash,
    save_result,
)
from epigenetics.scripts.leaderboard_report import main as leaderboard_main

VALID = {
    "task": "methylation_prediction",
    "split_id": "abc123",
    "seed": 0,
    "model": "per_cpg_mean",
    "metric_values": {"mae": 0.14, "pearson_r": 0.51},
    "manifest_hash": "a" * 64,
}


def _result(**overrides) -> BenchmarkResult:
    data = {**VALID, **overrides}
    return BenchmarkResult.from_dict(data)


def test_valid_result_roundtrip(tmp_path):
    r = _result()
    path = save_result(r, tmp_path / "r.json")
    loaded = BenchmarkResult.load(path)
    assert loaded.model == "per_cpg_mean"
    assert loaded.metric_values["pearson_r"] == pytest.approx(0.51)


def test_missing_manifest_hash_rejected(tmp_path):
    path = tmp_path / "bad.json"
    data = {k: v for k, v in VALID.items() if k != "manifest_hash"}
    path.write_text(json.dumps(data))
    with pytest.raises(ResultError, match="manifest_hash"):
        BenchmarkResult.load(path)


def test_missing_seed_rejected():
    with pytest.raises(ResultError, match="seed"):
        _result(seed=None)


def test_missing_metrics_rejected():
    with pytest.raises(ResultError, match="metric_values"):
        _result(metric_values={})


def test_bad_manifest_hash_rejected():
    with pytest.raises(ResultError, match="hex"):
        _result(manifest_hash="not-a-hash!")


def test_non_numeric_metric_rejected():
    with pytest.raises(ResultError, match="numeric"):
        _result(metric_values={"mae": "high"})


def test_load_results_collects_errors(tmp_path):
    save_result(_result(model="good"), tmp_path / "good.json")
    (tmp_path / "bad.json").write_text(json.dumps({"task": "x"}))
    valid, errors = load_results(tmp_path)
    assert len(valid) == 1
    assert valid[0].model == "good"
    assert len(errors) == 1
    assert "bad.json" in errors[0]


def test_render_markdown_contains_pass_fail():
    suite = load_task_suite()
    passing = _result(model="knn", metric_values={"mae": 0.10, "pearson_r": 0.65})
    failing = _result(model="mean", metric_values={"mae": 0.20, "pearson_r": 0.30})
    md = render_markdown([passing, failing], suite)
    assert "## Summary" in md
    assert "## Per-task detail" in md
    assert "methylation_prediction" in md
    assert "FAIL" in md
    assert "pass" in md


def test_render_markdown_unknown_task_still_renders():
    md = render_markdown([_result(task="mystery_task")], {})
    assert "mystery_task" in md


def test_render_html_escapes_model():
    html = render_html([_result(model="<script>")], {})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_pass_bar_checks_every_declared_metric():
    suite = load_task_suite()
    # pearson_r clears its floor but mae violates the task's error ceiling
    md = render_markdown([_result(metric_values={"pearson_r": 0.9, "mae": 0.9})], suite)
    assert "(FAIL)" in md


def test_leaderboard_sorts_lower_is_better_ascending():
    suite = load_task_suite()
    good = _result(task="age_prediction", metric_values={"mae": 2.0}, model="good")
    bad = _result(task="age_prediction", metric_values={"mae": 20.0}, model="bad")
    md = render_markdown([bad, good], suite)
    assert md.index("`good`") < md.index("`bad`")


def test_perturbation_records_rank_by_declared_mae_direction():
    suite = load_task_suite()
    good = _result(
        task="perturbation_response",
        metric_values={"mae": 0.03, "sign_accuracy": 0.95},
        model="good",
    )
    bad = _result(
        task="perturbation_response",
        metric_values={"mae": 0.07, "sign_accuracy": 0.50},
        model="bad",
    )
    md = render_markdown([bad, good], suite)
    assert md.index("`good`") < md.index("`bad`")


def test_imputation_pass_bar_uses_declared_direction():
    suite = load_task_suite()
    passing = _result(task="imputation", metric_values={"mae_at_30pct": 0.05})
    assert "(pass)" in render_markdown([passing], suite)
    failing = _result(task="imputation", metric_values={"mae_at_30pct": 0.20})
    assert "(FAIL)" in render_markdown([failing], suite)


def test_malformed_metric_values_type_rejected():
    with pytest.raises(ResultError, match="dict"):
        _result(metric_values=["mae"])


def test_non_string_manifest_hash_rejected():
    with pytest.raises(ResultError, match="string"):
        _result(manifest_hash=123)


def test_manifest_hash_deterministic():
    assert manifest_hash({"b": 1, "a": 2}) == manifest_hash('{"a": 2, "b": 1}')


def test_cli_writes_report_and_rejects_bad(tmp_path, capsys):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    save_result(_result(), results_dir / "ok.json")
    (results_dir / "incomplete.json").write_text(json.dumps({"task": "x"}))
    out = tmp_path / "leaderboard.md"
    rc = leaderboard_main(["--results-dir", str(results_dir), "--out", str(out)])
    assert rc == 0
    assert "leaderboard" in out.read_text().lower()
    assert "rejected" in capsys.readouterr().err


def test_cli_strict_fails_on_rejected(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    save_result(_result(), results_dir / "ok.json")
    (results_dir / "incomplete.json").write_text(json.dumps({"task": "x"}))
    rc = leaderboard_main(["--results-dir", str(results_dir), "--out", str(tmp_path / "l.md"), "--strict"])
    assert rc == 1


def test_cli_all_invalid_fails(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    (results_dir / "bad.json").write_text(json.dumps({"task": "x"}))
    rc = leaderboard_main(["--results-dir", str(results_dir), "--out", str(tmp_path / "l.md")])
    assert rc == 1


def test_build_report(tmp_path):
    results_dir = tmp_path / "results"
    results_dir.mkdir()
    save_result(_result(), results_dir / "ok.json")
    md, errors = build_report(results_dir)
    assert "methylation_prediction" in md
    assert errors == []
