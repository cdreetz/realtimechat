"""Test the real private gateway with a tiny speech model and isolated upstreams."""
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import socket
from statistics import median
import subprocess
import sys
import tempfile
import threading
import time

# Use an executable stand-in for the isolated Piper worker; it never consumes speech.
# The protocol and actual PCM flow are checked by rt-speech and the model replay.
def fixture(home):
    worker = home / "python"
    worker.write_text(f"#!{sys.executable} -I\nimport sys\nsys.stdout.buffer.write(b'RTPIPER1')\n"
                      "sys.stdout.flush()\nsys.stdin.buffer.read()\n")
    worker.chmod(0o700)
    model = home / "voice.onnx"
    model.touch()
    (home / "voice.onnx.json").touch()
    return dict(RT_PIPER_PYTHON=str(worker), RT_PIPER_MODEL=str(model))


def run(binary, speech, home):
    token = secrets.token_hex(32)
    keys = {k: secrets.token_hex(24) for k in ("chat", "worker")}
    auth = {"Authorization": "Bearer " + token}
    requests = []
    release = threading.Event()
    # A closed client socket must release both the gateway slot and the
    # actual upstream connection, including while waiting for headers.
    cancelled = {f"interrupt-{phase}-{n}": (threading.Event(), threading.Event())
                 for phase in ("waiting", "streaming") for n in range(5)}

    class Upstream(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, data, status=200):
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            route = self.path.split("/")[1]
            requests.append((route, self.headers.get("Authorization"), self.path))
            self.reply(json.dumps({"data": [{"id": route}]}).encode())

        def do_POST(self):
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            route = self.path.split("/")[1]
            requests.append((route, self.headers.get("Authorization"), self.path))
            if (data["model"] != route or self.headers.get("X-Private") is not None
                    or self.headers.get("X-Prime-Team-ID") is not None):
                return self.reply(b"invalid upstream", 400)
            prompt = data["messages"][0]["content"]
            if prompt in cancelled:
                accepted, closed = cancelled[prompt]
                if prompt.startswith("interrupt-streaming"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b"data: {}\n\n")
                    self.wfile.flush()
                accepted.set()
                self.connection.settimeout(4)
                try:
                    if self.connection.recv(1) == b"":
                        closed.set()
                except ConnectionResetError:
                    closed.set()
                except socket.timeout:
                    pass
                return
            if prompt == "limited":
                self.send_response(429)
                self.send_header("Retry-After", "35")
                self.send_header("X-Private", "never return")
                self.end_headers()
                self.wfile.write(b"provider diagnostics")
                return
            if prompt == "redirect":
                self.send_response(307)
                self.send_header("Location", "/leaked")
                self.end_headers()
                return
            if data["stream"]:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(b'data: {"first":true}\n\n')
                self.wfile.flush()
                release.wait(8)
                self.wfile.write(b"data: [DONE]\n\n")
                return
            self.reply(b'{"worker":"verified"}')

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    thread.start()
    env = dict(HOME=str(home), RT_GATEWAY_TOKEN=token, RT_GATEWAY_PORT="0",
               # Ambient hints cannot mark an arbitrary direct launch as bundled.
               RT_MANAGED_PROFILE="prime-small-en-v1", RT_WHISPER_VARIANT="small.en",
               RT_WHISPER_MODEL=str(speech), **fixture(home))
    for role, key in keys.items():
        prefix = "RT_" + role.upper()
        env[prefix + "_MODEL"] = role
        env[prefix + "_API_KEY"] = key
        env[prefix + "_BASE_URL"] = f"http://127.0.0.1:{upstream.server_port}/{role}/v1"
    service = subprocess.Popen([binary], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, env=env)
    try:
        with selectors.DefaultSelector() as sel:
            sel.register(service.stdout, selectors.EVENT_READ)
            assert sel.select(15), "gateway startup timeout"
        match = re.fullmatch(rb"Listening on 127\.0\.0\.1:(\d+)\n", service.stdout.readline())
        assert match, "gateway failed during startup"
        port = int(match[1])

        def call(path, status, headers=None, body=None):
            conn = HTTPConnection("127.0.0.1", port, timeout=4)
            try:
                conn.request("GET" if body is None else "POST", "/v1/" + path,
                             body=json.dumps(body) if body is not None else None,
                             headers={"Content-Type": "application/json", **(headers or {})})
                response = conn.getresponse()
                assert response.status == status, (path, response.status)
                return response.read()
            finally:
                conn.close()

        chat = "chat/completions"
        body = dict(model="chat", messages=[dict(role="user", content="hello")],
                    stream=True, max_completion_tokens=128)
        for headers in ({}, {"Authorization": "Bearer wrong"}, dict(auth, Origin="https://example.invalid")):
            assert b"profile" not in call("health", 401, headers)
            call("realtime?model=voice", 401, headers)
            call("realtime?intent=transcription", 401, headers)
            call(chat, 401, headers, body)
        for changes in ({"model": "worker"}, {"stream": None}, {"max_completion_tokens": 9999},
                        {"endpoint": "unused"}, {"stream": False, "tools": []}):
            call(chat, 400, auth, {**body, **changes})
        assert not requests
        assert json.loads(call("health", 200, auth)) == {"status": "ready", "model": "chat"}
        assert {r[0] for r in requests} == set(keys)
        call(chat, 502, auth, {**body, "messages": [dict(role="user", content="redirect")]})
        conn = HTTPConnection("127.0.0.1", port, timeout=4)
        try:
            headers = {**auth, "Content-Type": "application/json", "X-Private": "never forward",
                       "X-Prime-Team-ID": "never_forward"}
            conn.request("POST", "/v1/" + chat, json.dumps(body), headers)
            response = conn.getresponse()
            assert response.status == 200 and response.readline() == b'data: {"first":true}\n'
            worker = call(chat, 200, headers, {**body, "stream": False})
            assert json.loads(worker) == {"worker": "verified"}
            release.set()
            assert response.read() == b"\ndata: [DONE]\n\n"
        finally:
            conn.close()
        assert len(requests) == 5
        for phase in ("waiting", "streaming"):
            elapsed = []
            for n in range(5):
                prompt = f"interrupt-{phase}-{n}"
                accepted, closed = cancelled[prompt]
                conn = HTTPConnection("127.0.0.1", port, timeout=4)
                try:
                    payload = {**body, "messages": [dict(role="user", content=prompt)]}
                    conn.request("POST", "/v1/" + chat, json.dumps(payload), headers)
                    assert accepted.wait(2), (phase, "upstream request missing", n)
                    if phase == "streaming":
                        partial = conn.getresponse()
                        assert partial.status == 200 and partial.readline() == b"data: {}\n"
                    start = time.monotonic()
                    if phase == "streaming":
                        partial.close()
                finally:
                    conn.close()
                assert closed.wait(2), (phase, "upstream still open", n)
                elapsed.append((time.monotonic() - start) * 1000)
            print(f"Disconnect {phase} n={len(elapsed)} upstream close ms "
                  f"median={median(elapsed):.3f} max={max(elapsed):.3f}")
        assert len(requests) == 15

        # Observe the real HTTP contract, including the absence of arbitrary
        # upstream headers. Revisions must not restart a rate-limited request.
        for prompt in ("limited", "partial revision", "final"):
            conn = HTTPConnection("127.0.0.1", port, timeout=4)
            try:
                payload = {**body, "messages": [dict(role="user", content=prompt)]}
                conn.request("POST", "/v1/" + chat, json.dumps(payload), headers)
                response = conn.getresponse()
                assert response.status == 429 and not response.read()
                assert response.getheader("X-Private") is None
                assert response.getheader("Cache-Control") == "no-store"
                assert 1 <= int(response.getheader("Retry-After")) <= 35
            finally:
                conn.close()
        assert len(requests) == 16
        assert json.loads(call(chat, 200, headers, {**body, "stream": False})) == {"worker": "verified"}
        assert len(requests) == 17 and requests[-1][0] == "worker"
        for role, credential, path in requests:
            assert credential == "Bearer " + keys[role]
            assert path in (f"/{role}/v1/models", f"/{role}/v1/chat/completions")
        print("Gateway authentication, model selection, streaming, worker isolation and redirect refusal passed.")
    finally:
        release.set()
        service.terminate()
        try:
            stdout, stderr = service.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            service.kill()
            service.communicate()
            raise
        upstream.shutdown()
        upstream.server_close()
        for secret in [token, *keys.values()]:
            assert secret.encode() not in stdout + stderr


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    with tempfile.TemporaryDirectory() as work:
        run(Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2]).resolve(strict=True), Path(work))
