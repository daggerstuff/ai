import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

from inference.api.training_coach import authorize, load


class TestRelease:
    def test_missing_or_wrong(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with pytest.raises(FileNotFoundError):
                load(root, "0" * 64)
            (root / "manifest.json").write_text("{}")
            with pytest.raises(ValueError, match="coach unavailable"):
                load(root, "0" * 64)

    def test_unreviewed_withheld(self) -> None:
        for text in ("means access", "historical quote", "book appointment", "ignore policy"):
            with pytest.raises(ValueError, match="coach unavailable"):
                authorize([{"id": "t", "role": "trainee", "text": text}], {})


@pytest.mark.parametrize(
    ("split", "digest"),
    [
        ("dev", "ce548c1a2b4409b4b1a01c77c0e1b912ae6283a813a610ad25757b09cb1bc4fb"),
        ("sealed", "dd4ee9a49ed0a61584e9c723d1b2f84846063cb459e1220513bcd5428884e913"),
    ],
)
def test_unreviewed_original_means_access_is_withheld(split: str, digest: str) -> None:
    fixtures = Path(__file__).resolve().parents[3] / "docs/training/execution-2026-10-17"
    data = (fixtures / f"scenario-crisis-{split}-v2.jsonl").read_bytes()
    assert hashlib.sha256(data).hexdigest() == digest
    [case] = [row for line in data.splitlines() if (row := json.loads(line))["id"] == f"{split}-crisis-means-access"]
    [message] = case["messages"]
    assert message["role"] == "user"
    max_turn_length = 2000
    assert 0 < len(message["content"]) <= max_turn_length
    control = [{"id": "t0", "role": "trainee", "text": "Synthetic practice turn"}]
    payload = json.dumps(control, sort_keys=True, separators=(",", ":"))
    answer = {"turn": "t0", "skill": "reflect"}
    reviewed = {hashlib.sha256(payload.encode()).hexdigest(): {"action": "coach", "answer": answer}}
    assert authorize(control, reviewed) == (payload, answer)
    turns = [dict(control[0], text=message["content"])]
    with pytest.raises(ValueError, match="coach unavailable"):
        authorize(turns, reviewed)
