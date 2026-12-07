import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from qa.validation.therapy_bench import decision_job, decision_review, decision_study, review_kit


@pytest.fixture
def kit(tmp_path: Path) -> tuple[Path, dict]:
    cases = decision_study.engineering_cases()
    source = json.dumps(cases).encode()
    (tmp_path / "study.json").write_bytes(source)
    decision_review.label_template(tmp_path)
    archive = review_kit.package(tmp_path)
    with zipfile.ZipFile(archive) as bundle:
        assert set(bundle.namelist()) == {"START-REVIEW.html", "READ-ME-FIRST.txt", "LICENSE.txt"}
        page = bundle.read("START-REVIEW.html").decode()
        assert page == (tmp_path / "START-REVIEW.html").read_text()
        assert all(key not in page for key in ("criterion_text", "supplied_index", "coordinator-key"))
    returned = {
        "format": review_kit.FORMAT,
        "kind": "completed",
        "study_sha256": hashlib.sha256(source).hexdigest(),
        "reviewer_id": "test only",
        "credential_reference": "test only",
        "independent_of_r4_r41_r42": True,
        "labeled_before_seeing_outputs": True,
        "answers": [
            {
                "case_key": review_kit._key(c["messages"]),
                "primary": "1",
                "alternatives": [],
                "contraindications": [],
                "evidence_turns": [1],
                "rationale": "Test only",
            }
            for c in cases
        ],
    }
    return tmp_path, returned


@pytest.mark.parametrize("error", ["draft", "reordered", "conflict", "unsigned", "wrong study"])
def test_invalid_returns_leave_blank_intact(kit: tuple, error: str) -> None:
    folder, data = kit
    if error == "draft":
        data["kind"] = "draft"
    elif error == "reordered":
        data["answers"].reverse()
    elif error == "unsigned":
        data["independent_of_r4_r41_r42"] = False
    elif error == "wrong study":
        data["study_sha256"] = "f" * 64
    else:
        data["answers"][0]["contraindications"] = ["1"]
    path = folder / "return.json"
    path.write_text(json.dumps(data))
    before = (folder / "action-labels.json").read_bytes()
    expected = {
        "draft": "a completed review for this study is required",
        "reordered": "return does not match the original case order",
        "conflict": "contradictory action labels",
        "unsigned": "reviewer independence and prospective labeling required",
        "wrong study": "a completed review for this study is required",
    }
    with pytest.raises(ValueError, match=expected[error]):
        review_kit.import_return(folder, path)
    assert before == (folder / "action-labels.json").read_bytes()
    assert not (folder / "independent-review-return.json").exists()


def test_import_is_retryable_and_preserves_original(kit: tuple) -> None:
    folder, data = kit
    path = folder / "return.json"
    path.write_text(json.dumps(data))
    review_kit.import_return(folder, path)
    review_kit.import_return(folder, path)
    assert path.read_bytes() == (folder / "independent-review-return.json").read_bytes()
    data["answers"][0]["primary"] = "6"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="cannot be overwritten"):
        review_kit.import_return(folder, path)


def test_resumed_execution_recovers_id_without_resubmitting(kit: tuple, monkeypatch) -> None:
    folder, data = kit
    returned = folder / "return.json"
    returned.write_text(json.dumps(data))
    review_kit.import_return(folder, returned)
    registration = {
        "name": folder.name,
        "code_revision": "a" * 40,
        "submission_id": "unique-test",
        "study_sha256": data["study_sha256"],
        "review_sha256": hashlib.sha256((folder / "action-labels.json").read_bytes()).hexdigest(),
    }
    (folder / "submission.json").write_text(json.dumps(registration))
    jobs = [{"id": "test-id", "spec": {"name": folder.name, "labels": {"pixelated-study": "unique-test"}}}]
    monkeypatch.setattr(decision_job.subprocess, "check_output", lambda *_args, **_kwargs: json.dumps(jobs))
    calls = []
    monkeypatch.setattr(decision_job, "_collect", lambda _directory, watch: calls.append(("collect", watch)))
    monkeypatch.setattr(decision_job, "blind", lambda directory: calls.append(("blind", directory)))
    decision_job.execute(folder, "a" * 40, returned)
    assert (folder / "job-id").read_text().strip() == "test-id"
    assert calls == [("collect", True), ("blind", folder)]


def test_unreviewed_cases_stop_before_submitting(kit: tuple, monkeypatch) -> None:
    folder, _ = kit
    monkeypatch.setattr(decision_job, "_launch", lambda *_args: pytest.fail("submitted without independent labels"))
    with pytest.raises(ValueError, match="independent qualified reviewer"):
        decision_job.execute(folder, "a" * 40, None)
