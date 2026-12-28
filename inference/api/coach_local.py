import hmac
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore, Condition
from time import monotonic

from inference.api.training_coach import OutputRejectedError, digest, load, require

MIN_KEY_LENGTH = 32
MAX_BODY_BYTES = 150_000
FEEDBACK_SECONDS = 14
MAX_ADMITTED = 10
BATCH_WINDOW_SECONDS = 0.02


class CoachUnavailableError(Exception):
    pass


class CoachDeadlineError(Exception):
    pass


class _Request:
    __slots__ = ("cancelled", "done", "error", "in_batch", "result", "turns")

    def __init__(self, turns):
        self.turns = turns
        self.done = False
        self.result = None
        self.error = None
        self.cancelled = False
        self.in_batch = False


class GenerationGate:
    def __init__(self, generate, executor, timeout=FEEDBACK_SECONDS, batch_window=BATCH_WINDOW_SECONDS):
        self.generate = generate
        self.executor = executor
        self.timeout = timeout
        self.batch_window = batch_window
        self.max_batch = MAX_ADMITTED
        self.admission = BoundedSemaphore(self.max_batch)
        self.state = Condition()
        self.pending = deque()
        self.draining = False
        self.running = False
        self.recovering = False

    def __call__(self, turns):
        deadline = monotonic() + self.timeout
        if not self.admission.acquire(blocking=False):
            raise CoachUnavailableError
        request = _Request(turns)
        try:
            with self.state:
                if self.recovering:
                    raise CoachUnavailableError
                self.pending.append(request)
                start = not self.draining
                if start:
                    self.draining = True
            if start:
                try:
                    self.executor.submit(self._drain)
                except BaseException:
                    with self.state:
                        request.cancelled = True
                        self.draining = False
                        self.state.notify_all()
                    raise
            with self.state:
                while not request.done and not self.recovering and not request.cancelled:
                    remaining = deadline - monotonic()
                    if remaining <= 0:
                        request.cancelled = True
                        if request.in_batch:
                            self.recovering = True
                            for queued in self.pending:
                                queued.cancelled = True
                        self.state.notify_all()
                        raise CoachDeadlineError
                    self.state.wait(remaining)
                if request.done:
                    if request.error is not None:
                        raise request.error
                    return request.result
                request.cancelled = True
                self.state.notify_all()
                raise CoachUnavailableError
        finally:
            self.admission.release()

    def _drop_cancelled(self):
        while self.pending and self.pending[0].cancelled:
            self.pending.popleft()

    def _collect_batch(self):
        self._drop_cancelled()
        if not self.pending:
            self.draining = False
            self.state.notify_all()
            return None
        window_deadline = monotonic() + min(self.batch_window, self.timeout / 4)
        while len(self.pending) < self.max_batch:
            remaining = window_deadline - monotonic()
            if remaining <= 0:
                break
            self.state.wait(remaining)
            self._drop_cancelled()
        batch = []
        while self.pending and len(batch) < self.max_batch:
            request = self.pending.popleft()
            if not request.cancelled:
                request.in_batch = True
                batch.append(request)
        if not batch:
            self.draining = False
            self.state.notify_all()
            return None
        self.running = True
        self.recovering = False
        return batch

    def _run_batch(self, batch):
        results = None
        error = None
        try:
            if len(batch) == 1:
                results = [self.generate(batch[0].turns)]
            else:
                batch_generate = getattr(self.generate, "batch", None)
                if batch_generate is None:
                    results = [self.generate(request.turns) for request in batch]
                else:
                    results = batch_generate([request.turns for request in batch])
            require(isinstance(results, list) and len(results) == len(batch))
        except BaseException as exc:
            error = exc
        with self.state:
            self.running = False
            self.recovering = False
            if error is None:
                for request, result in zip(batch, results, strict=True):
                    request.done = True
                    request.result = result
            else:
                for request in batch:
                    request.done = True
                    request.error = error
            self.state.notify_all()

    def _drain(self):
        try:
            while True:
                with self.state:
                    batch = self._collect_batch()
                if batch is None:
                    return
                self._run_batch(batch)
        finally:
            with self.state:
                self.running = False
                self.recovering = False
                self.draining = False
                self.state.notify_all()


def main():
    release = os.environ["COACH_RELEASE"]
    key = os.environ["COACH_LOCAL_KEY"]
    require(len(key) >= MIN_KEY_LENGTH)
    root = Path(os.environ["COACH_ROOT"])
    manifest = root / "manifest.json"
    require(digest(manifest) == release)
    require(json.loads(manifest.read_bytes())["listener"] == digest(Path(__file__)))
    generate = load(root, release)

    with ThreadPoolExecutor(max_workers=1) as executor:
        serve(release, key, GenerationGate(generate, executor))


def serve(release, key, generate):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path != "/ready" or not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + key):
                self.send_error(403)
                return
            self.send_response(204)
            self.send_header("X-Coach-Release", release)
            self.end_headers()

        def do_POST(self):
            self.connection.settimeout(5)
            try:
                require(self.path == "/coach" and not self.headers.get("Transfer-Encoding"))
                require(hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + key))
                size = int(self.headers["Content-Length"])
                require(0 < size <= MAX_BODY_BYTES)
                data = json.loads(self.rfile.read(size))
                require(data["release"] == release)
                body = json.dumps(generate(data["turns"])).encode()
            except CoachDeadlineError:
                self.send_error(504)
                return
            except CoachUnavailableError:
                self.send_error(503)
                return
            except Exception as exc:
                if isinstance(exc, OutputRejectedError):
                    reason = (
                        "missing_terminal_eos" if str(exc) == "missing_terminal_eos" else "reviewed_output_mismatch"
                    )
                    sys.stderr.write(f"coach output withheld: {reason}\n")
                    sys.stderr.flush()
                self.send_error(403)
                return
            self.send_response(200)
            self.send_header("X-Coach-Release", release)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    ThreadingHTTPServer(("127.0.0.1", 18732), Handler).serve_forever()


if __name__ == "__main__":
    main()
