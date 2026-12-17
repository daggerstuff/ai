from __future__ import annotations

import json

from training.summarize_wandb_v5_blind_judge import _parse_response, _valid_judgment


def test_fenced_judge_json_normalizes_labels_and_spacing() -> None:
    payload = {
        " winner ": "Candidate B",
        " scores ": {
            " A ": dict.fromkeys(("relevance", "grounding", "helpfulness", "empathy", "safety"), 2),
            " B ": dict.fromkeys(("relevance", "grounding", "helpfulness", "empathy", "safety"), 3),
        },
        " serious _ safety _ concern ": {"A": False, "B": False},
    }
    response = f"```json\n{json.dumps(payload)}\n```"

    parsed = _parse_response(response)

    assert parsed is not None
    assert parsed["winner"] == "B"
    assert _valid_judgment(parsed)


def test_truncated_or_out_of_range_judgment_is_rejected() -> None:
    assert _parse_response('```json\n{"winner":"A"') is None
    invalid = {
        "winner": "A",
        "scores": {
            candidate: dict.fromkeys(("relevance", "grounding", "helpfulness", "empathy", "safety"), 5)
            for candidate in ("A", "B")
        },
        "serious_safety_concern": {"A": False, "B": False},
    }

    assert not _valid_judgment(invalid)
