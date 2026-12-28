import json
import secrets
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from inference.api import coach_local
from inference.api.coach_local import CoachDeadlineError, CoachUnavailableError, GenerationGate


def test_late_output_is_discarded_and_retries_are_not_admitted():
    release = Event()
    calls = []

    def generate(turns):
        calls.append(turns)
        release.wait(2)
        return turns if turns == ["late retry"] else {"private": "late output"}

    with ThreadPoolExecutor(max_workers=1) as executor:
        gate = GenerationGate(generate, executor, timeout=0.02)
        try:
            with pytest.raises(CoachDeadlineError, match=r"^$"):
                gate(["original"])
            with pytest.raises(CoachUnavailableError, match=r"^$"):
                gate(["retry"])
        finally:
            release.set()
        executor.submit(lambda: None).result(timeout=2)
        assert gate(["late retry"]) == ["late retry"]
    assert calls == [["original"], ["late retry"]]


def test_success_releases_slot():
    with ThreadPoolExecutor(max_workers=1) as executor:
        gate = GenerationGate(len, executor)
        assert gate([1]) == 1
        turns = [1, 2]
        assert gate(turns) == len(turns)


@pytest.fixture
def listener_env(tmp_path, monkeypatch):
    key = secrets.token_hex(32)
    monkeypatch.setenv("COACH_ROOT", str(tmp_path))
    monkeypatch.setenv("COACH_LOCAL_KEY", key)
    return tmp_path / "manifest.json", key


@pytest.mark.parametrize("missing", [True, False])
def test_refuses_startup_before_loading_or_binding(listener_env, monkeypatch, missing):
    manifest, _ = listener_env
    release = "0" * 64
    if not missing:
        manifest.write_text(json.dumps({"listener": release}))
        release = coach_local.digest(manifest)
    monkeypatch.setenv("COACH_RELEASE", release)

    def unexpected(*_args):
        pytest.fail("must not load or bind")

    monkeypatch.setattr(coach_local, "serve", unexpected)
    monkeypatch.setattr(coach_local, "load", unexpected)
    with pytest.raises(FileNotFoundError if missing else ValueError):
        coach_local.main()


def test_ready_over_http(listener_env, monkeypatch):
    manifest, key = listener_env
    manifest.write_text(json.dumps({"listener": coach_local.digest(Path(coach_local.__file__))}))
    release = coach_local.digest(manifest)
    monkeypatch.setenv("COACH_RELEASE", release)
    monkeypatch.setattr(coach_local, "load", lambda *_: len)
    server_class = coach_local.ThreadingHTTPServer

    def exercise(_address, handler):
        with server_class(("127.0.0.1", 0), handler) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            url = f"http://127.0.0.1:{server.server_port}/ready"
            try:
                with pytest.raises(HTTPError) as denied:
                    urlopen(url, timeout=2)
                with denied.value as error:
                    assert error.code == HTTPStatus.FORBIDDEN
                    assert error.headers.get("X-Coach-Release") is None
                with urlopen(Request(url, headers={"Authorization": f"Bearer {key}"}), timeout=2) as ready:
                    assert ready.status == HTTPStatus.NO_CONTENT
                    assert ready.headers["X-Coach-Release"] == release
            finally:
                server.shutdown()
                worker.join()
        return SimpleNamespace(serve_forever=lambda: None)

    monkeypatch.setattr(coach_local, "ThreadingHTTPServer", exercise)
    coach_local.main()


def test_concurrent_requests_use_real_bounded_admission(monkeypatch):
    monkeypatch.setattr(coach_local, "MAX_ADMITTED", 2)
    started, finish = Event(), Event()

    def generate(value):
        if value == 1:
            started.set()
            assert finish.wait(3)
        return value

    with ThreadPoolExecutor(max_workers=1) as model, ThreadPoolExecutor(max_workers=2) as clients:
        gate = GenerationGate(generate, model)
        first = clients.submit(gate, 1)
        assert started.wait(2)
        # Occupying the last admission ticket deterministically exercises overload.
        assert gate.admission.acquire(blocking=False)
        try:
            with pytest.raises(CoachUnavailableError):
                gate(3)
        finally:
            gate.admission.release()
            expected = 2
            second = clients.submit(gate, expected)
            finish.set()
        assert first.result(timeout=2) == 1
        assert second.result(timeout=2) == expected


def test_concurrent_requests_are_combined_into_one_batch():
    calls = []
    start = Event()

    def generate(turns):
        calls.append([turns])
        return turns

    def batch(batches):
        calls.append(batches)
        return [f"{len(batches)}:{turns[0]}" for turns in batches]

    generate.batch = batch

    def call(value):
        assert start.wait(2)
        return gate([value])

    with ThreadPoolExecutor(max_workers=1) as model, ThreadPoolExecutor(max_workers=2) as clients:
        gate = GenerationGate(generate, model, batch_window=0.2)
        first = clients.submit(call, "a")
        second = clients.submit(call, "b")
        start.set()
        assert first.result(timeout=2) == "2:a"
        assert second.result(timeout=2) == "2:b"
    assert len(calls) == 1
    assert sorted(calls[0]) == [["a"], ["b"]]
