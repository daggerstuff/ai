import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from inference.api import coach_acceptance, training_coach
from inference.api.coach_faculty_packet import prepare

REVISION = "a" * 40
ADAPTER = "adapter/adapter_model.safetensors"
TURNS = [{"id": "t0", "role": "trainee", "text": "That sounds frustrating."}]
ANSWER = {"turn": "t0", "skill": "reflect"}


@pytest.fixture
def release(tmp_path, monkeypatch):
    root = tmp_path / "release"
    files = {}
    for name in (
        "base/config.json",
        "base/tokenizer.json",
        "base/tokenizer_config.json",
        "base/model.safetensors",
        ADAPTER,
        "adapter/adapter_config.json",
    ):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files[name] = training_coach.digest(path)
    monkeypatch.setattr(training_coach, "version", lambda _: "fixture")
    payload = json.dumps(TURNS, sort_keys=True, separators=(",", ":"))
    crisis_patterns = [[p, "i"] for p in sorted(training_coach.CRISIS_LEXICON)]
    crisis_sha = hashlib.sha256(json.dumps(crisis_patterns, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    advice_patterns = [[p, "i"] for p in training_coach.CLINICAL_ADVICE_PATTERNS]
    advice_sha = hashlib.sha256(json.dumps(advice_patterns, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    manifest = root / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "reference": training_coach.REFERENCE,
                "version": "v0",
                "base": "Qwen/Qwen3-8B",
                "revision": REVISION,
                "adapter_sha256": files[ADAPTER],
                "files": files,
                "code": training_coach.digest(Path(training_coach.__file__)),
                "versions": dict.fromkeys(("torch", "transformers", "peft", "safetensors", "tokenizers"), "fixture"),
                "crisis_patterns": crisis_patterns,
                "crisis_patterns_sha256": crisis_sha,
                "clinical_advice_patterns": advice_patterns,
                "clinical_advice_patterns_sha256": advice_sha,
                "reviewed": {hashlib.sha256(payload.encode()).hexdigest(): {"action": "coach", "answer": ANSWER}},
            }
        )
    )
    return root, training_coach.digest(manifest), files[ADAPTER]


@pytest.mark.parametrize(("revision", "adapter"), [("", None), ("c" * 40, None), (REVISION, ""), (REVISION, "c" * 64)])
def test_rejects_provenance_before_loader(release, monkeypatch, revision, adapter):
    root, digest, original_adapter = release
    loader = Mock()
    monkeypatch.setattr(coach_acceptance, "load", loader)
    with pytest.raises(ValueError, match="coach unavailable"):
        coach_acceptance.accept(root, digest, revision, original_adapter if adapter is None else adapter, TURNS)
    loader.assert_not_called()


def test_corrupt_adapter_exits_without_receipt_or_model_initialization(release, tmp_path, monkeypatch, capsys):
    root, digest, adapter = release
    assert training_coach.verify(root, digest)["adapter_sha256"] == adapter
    (root / ADAPTER).write_bytes(b"different adapter bytes")
    model_import = Mock(side_effect=AssertionError("model initialization reached"))
    monkeypatch.setattr(training_coach, "import_module", model_import)
    turns = tmp_path / "turns.json"
    turns.write_text(json.dumps(TURNS))
    monkeypatch.setattr(
        "sys.argv",
        [
            "coach_acceptance",
            "--root",
            str(root),
            "--release",
            digest,
            "--original-revision",
            REVISION,
            "--independent-adapter-digest",
            adapter,
            "--turns",
            str(turns),
        ],
    )
    with pytest.raises(SystemExit) as error:
        coach_acceptance.main()
    assert error.value.code == 1
    model_import.assert_not_called()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "no receipt issued" in captured.err


@pytest.mark.parametrize("field", [None, "release", "revision", "adapter_sha256", "transcript_sha256", "answer"])
def test_faculty_packet_binds_receipt(release, monkeypatch, field):

    root, digest, adapter = release
    monkeypatch.setattr(coach_acceptance, "load", lambda *_: lambda _: ANSWER)
    receipt = coach_acceptance.accept(root, digest, REVISION, adapter, TURNS)
    manifest = (root / "manifest.json").read_bytes()
    if field is None:
        packet = prepare(manifest, digest, receipt, TURNS)
        assert packet["status"] == "pending_faculty_review"
        assert packet["acceptance"] == receipt
        assert packet["synthetic_transcript"] == TURNS
        with pytest.raises(KeyError):
            prepare(manifest, digest, {}, TURNS)
        with pytest.raises(ValueError, match="coach unavailable"):
            prepare(manifest, digest, receipt, [dict(TURNS[0], text="Unreviewed text")])
    else:
        with pytest.raises(ValueError, match="coach unavailable"):
            prepare(manifest, digest, dict(receipt, **{field: {}}), TURNS)
