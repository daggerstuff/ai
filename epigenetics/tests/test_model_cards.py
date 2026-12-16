"""Tests for epigenetics.modelcards (PIX-5245)."""

from __future__ import annotations

import json
from pathlib import Path

from epigenetics.modelcards import (
    MODEL_CARDS,
    ResultRecord,
    base_model,
    build_all,
    claim_scan_violations,
    leaderboard_models,
    load_records,
    missing_sections,
    render_card,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "epigenetics" / "results"


def test_every_leaderboard_model_has_metadata_or_pending_card(tmp_path):
    records = load_records(RESULTS_DIR)
    grouped = leaderboard_models(records)
    written = build_all(results_dir=RESULTS_DIR, out_dir=tmp_path)
    card_files = {p.stem for p in tmp_path.glob("*.md") if p.name != "README.md"}
    assert set(grouped) <= card_files
    # every registry model is carded even without leaderboard records
    assert set(MODEL_CARDS) <= card_files
    assert len(written) == len(card_files) + 1  # + README index


def test_rendered_cards_have_required_sections_and_no_claims(tmp_path):
    build_all(results_dir=RESULTS_DIR, out_dir=tmp_path)
    for path in tmp_path.glob("*.md"):
        if path.name == "README.md":
            continue
        text = path.read_text()
        assert not missing_sections(text), f"{path.name}: missing sections"
        assert not claim_scan_violations(text), f"{path.name}: {claim_scan_violations(text)}"
        assert "not validated for any" in text  # disclaimer footer


def test_eval_table_pulls_live_metrics():
    records = load_records(RESULTS_DIR)
    nnls = [r for r in records if r.model == "nnls"]
    assert nnls, "expected nnls records on disk"
    card = render_card(MODEL_CARDS["nnls"], "nnls", nnls)
    assert "per_celltype_rmse_mean" in card
    assert nnls[0].manifest_hash[:12] in card


def test_unknown_model_gets_pending_card():
    rec = ResultRecord(
        model="mystery_model",
        task="t",
        split_id="s",
        split_type="synthetic",
        seed=0,
        metric_values={"mae": 1.0},
        manifest_hash="abc",
        notes="",
        git_sha="",
    )
    card = render_card(None, "mystery_model", [rec])
    assert "metadata pending" in card
    assert "mystery_model" in card


def test_repro_commands_reference_real_entrypoints():
    for name, meta in MODEL_CARDS.items():
        if not meta.repro_command:
            continue
        assert "epigenetics.scripts." in meta.repro_command, name
        script = meta.repro_command.split("epigenetics.scripts.")[1].split()[0]
        script_path = REPO_ROOT / "epigenetics" / "scripts" / f"{script}.py"
        # predict_demo lives on the unmerged pix-5240 PR branch
        assert script_path.exists() or "PR #" in meta.repro_command, (
            f"{name}: repro script {script}.py missing and no pending-PR note"
        )


def test_no_card_claims_clinical_utility_in_authored_fields():
    for name, meta in MODEL_CARDS.items():
        # authored prose fields are scanned directly (boilerplate footer
        # legitimately mentions clinical/diagnostic in the disclaimer)
        prose = " ".join(meta.intended_use) + " " + meta.summary
        assert not claim_scan_violations(f"## Intended use\n\n{prose}\n"), name


def test_base_model_groups_arms():
    assert base_model("grimage2019__no_composition") == "grimage2019"
    assert base_model("nnls") == "nnls"
    assert base_model("composition_control_ridge_loco") == "composition_control_ridge_loco"


def test_results_records_are_valid_json():
    # guard: every committed record parses and has required keys
    required = {"model", "task", "metric_values", "manifest_hash"}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text())
        assert required <= set(data), path.name


def test_index_is_written_into_requested_out_dir(tmp_path):
    repo_index = REPO_ROOT / "docs" / "research" / "epigenetics" / "model-cards" / "README.md"
    before = repo_index.read_text()
    written = build_all(results_dir=RESULTS_DIR, out_dir=tmp_path)
    index = tmp_path / "README.md"
    assert index in written
    assert index.exists()
    assert repo_index.read_text() == before


def test_nested_result_records_are_discovered(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    record = {
        "model": "nested_model",
        "task": "t",
        "split_id": "s",
        "split_type": "synthetic",
        "seed": 0,
        "metric_values": {"mae": 1.0},
        "manifest_hash": "abc",
    }
    (nested / "rec.json").write_text(json.dumps(record))
    assert {r.model for r in load_records(tmp_path)} == {"nested_model"}
