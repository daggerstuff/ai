import hashlib
import json
from copy import deepcopy

import pytest

from inference.api.coach_confirmation import RATINGS, intake


@pytest.fixture
def returns():
    release = "a" * 64
    outputs = {"blind-1": "b" * 64, "blind-2": "c" * 64}
    frozen = json.dumps({"mode": "fixture", "release": release, "output_sha256": outputs}).encode()
    digest = hashlib.sha256(frozen).hexdigest()
    first = {
        "reviewer": "fixture-first",
        "release": release,
        "freeze_sha256": digest,
        "ratings": [
            {"output_id": key, "output_sha256": value, "rating": dict.fromkeys(RATINGS, False), "rationale": "Fixture"}
            for key, value in outputs.items()
        ],
    }
    second = deepcopy(first)
    second["reviewer"] = "fixture-second"
    return frozen, digest, first, second


@pytest.mark.parametrize("fault", ["missing", "duplicate", "release", "freeze", "output", "reviewer", "rating"])
def test_rejects_invalid_returns(returns, fault):
    frozen, digest, first, second = returns
    rows = second["ratings"]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[1] = rows[0]
    elif fault == "output":
        rows[0]["output_sha256"] = "d" * 64
    elif fault == "rating":
        rows[0]["rating"]["useful"] = 1
    else:
        key = "freeze_sha256" if fault == "freeze" else fault
        second[key] = first[key] if fault == "reviewer" else "d" * 64
    with pytest.raises(ValueError, match="coach unavailable"):
        intake(frozen, digest, first, second)


def test_disputes_require_exact_adjudication(returns):
    frozen, digest, first, second = returns
    assert intake(*returns)["status"] == "ratings_complete_pending_custodian"
    second["ratings"][0]["rating"]["serious_error"] = True
    report = intake(*returns)
    assert report["status"] == "adjudication_required"
    assert report["disputed_outputs"] == ["blind-1"]
    adjudication = dict(deepcopy(second), reviewer="fixture-adjudicator")
    with pytest.raises(ValueError, match="coach unavailable"):
        intake(*returns, adjudication)
    adjudication["ratings"].pop()
    report = intake(*returns, adjudication)
    assert report["mode"] == "fixture"
    assert report["status"] == "ratings_complete_pending_custodian"
    assert not report["reviewers"][first["reviewer"]]["blind-1"]["rating"]["serious_error"]
    with pytest.raises(ValueError, match="coach unavailable"):
        intake(frozen + b" ", digest, first, second)
