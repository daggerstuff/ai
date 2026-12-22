import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from inference.api.training_coach import load, require

MIN_KEY_LENGTH = 32
MAX_BODY_BYTES = 150_000


def main():
    release = os.environ["COACH_RELEASE"]
    key = os.environ["COACH_LOCAL_KEY"]
    require(len(key) >= MIN_KEY_LENGTH)
    generate = load(Path(os.environ["COACH_ROOT"]), release)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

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
            except Exception:
                self.send_error(403)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", 18732), Handler).serve_forever()


if __name__ == "__main__":
    main()
