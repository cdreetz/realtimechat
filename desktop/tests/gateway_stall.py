"""Opt-in Linux TCP test. Run on an isolated test host from desktop/.

    python3 tests/gateway_stall.py target/release/rt-gateway /tmp/tiny.en.bin

Uses gateway.py's fake voice child and a loopback HTTP provider. The first
four clients never read even the response headers. A second wave holds all
four replacement slots concurrently before any original socket is closed.
Checks bracket release in real time, they do not infer an exact release time.

Exit 0 passes, 1 measures a capacity failure, 2 indicates an incomplete test.
Stages 1..6 are startup, fill, initial check, late check, replace, and finish.
"""
from contextlib import ExitStack, closing
import fcntl
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import selectors
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import termios
import threading
from time import monotonic, sleep

from gateway import fixture


HOST = "127.0.0.1"
PATH = "/v1/chat/completions"
SLOTS = 4
DEADLINE = 25
FIRST = b'data: {"first":true}\n\n'
DONE = b"data: [DONE]\n\n"
WORKER = b'{"worker":"ok"}'
# The upstream sends a complete bounded response as fast as TCP permits.
# Only the downstream stops reading. No artificial upstream wait on stalls.
BLOCK = b'data: {"delta":"' + b"x" * 16360 + b'"}\n\n'
PAYLOAD = FIRST + BLOCK * 252 + DONE


def check(ok):
    if not ok:
        raise ValueError()


def pause_until(when):
    sleep(max(0.0, when - monotonic()))


def queued(sock):
    # FIONREAD reports pending bytes without opening the receive window.
    return struct.unpack("I", fcntl.ioctl(sock, termios.FIONREAD, bytes(4)))[0]


def close_process(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=2)
    proc.stdout.close()


def run(binary, speech, home, metrics, stack):
    token = secrets.token_hex(32)
    keys = {role: secrets.token_hex(24) for role in ("chat", "worker")}
    sent = [0] * SLOTS
    started = [threading.Event() for _ in sent]
    release = threading.Event()
    invalid = threading.Event()

    class Server(ThreadingHTTPServer):
        def handle_error(self, *_):
            invalid.set()  # never include raw requests or exceptions in logs

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            self.connection.settimeout(35)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            role = "chat" if data["stream"] else "worker"
            check(self.path == "/" + role + PATH and data["model"] == role)
            check(self.headers.get("Authorization") == "Bearer " + keys[role])
            name = data["messages"][0]["content"]
            stall = name.startswith("stall-")
            body = PAYLOAD if stall else (FIRST + DONE if data["stream"] else WORKER)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream" if data["stream"] else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if stall:
                i = int(name.split("-")[1])
                check(sent[i] == 0)
                source = memoryview(body)
                try:
                    while sent[i] < len(body):
                        n = self.connection.send(source[sent[i]:])
                        check(n > 0)
                        sent[i] += n
                        if sent[i] >= 65536:
                            started[i].set()
                except (BrokenPipeError, ConnectionResetError):
                    pass  # dropping a stalled response can cancel an unfinished send
            elif name.startswith("hold-"):
                self.wfile.write(FIRST)
                check(release.wait(12))
                self.wfile.write(DONE)
            else:
                self.wfile.write(body)

    metrics["stage"] = 1
    check(sys.platform == "linux" and len(PAYLOAD) < 4 * 1024 * 1024)
    server = stack.enter_context(Server((HOST, 0), Provider))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    stack.callback(server.shutdown)
    env = dict(HOME=str(home), RT_GATEWAY_TOKEN=token, RT_GATEWAY_PORT="0",
               RT_WHISPER_MODEL=str(speech), **fixture(home))
    for role, key in keys.items():
        prefix = "RT_" + role.upper()
        env[prefix + "_MODEL"] = role
        env[prefix + "_API_KEY"] = key
        env[prefix + "_BASE_URL"] = f"http://{HOST}:{server.server_port}/{role}/v1"
    proc = subprocess.Popen([binary], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, start_new_session=True)
    stack.callback(close_process, proc)
    with selectors.DefaultSelector() as selector:
        selector.register(proc.stdout, selectors.EVENT_READ)
        check(selector.select(18))
    match = re.fullmatch(rb"Listening on 127\.0\.0\.1:(\d+)\n", proc.stdout.readline(128))
    check(match)
    port = int(match[1])
    auth = {"Content-Type": "application/json", "Authorization": "Bearer " + token}

    def send(conn, name):
        body = dict(model="chat", messages=[dict(role="user", content=name)],
                    stream=name != "worker", max_completion_tokens=128)
        conn.request("POST", PATH, json.dumps(body), auth)

    def probe(name):
        conn = stack.enter_context(closing(HTTPConnection(HOST, port, timeout=3)))
        send(conn, name)
        response = stack.enter_context(conn.getresponse())
        if response.status == 429:
            check(not response.read(1) and response.getheader("Retry-After") is None)
        elif response.status == 200:
            if name.startswith("hold-"):
                check(response.read(len(FIRST)) == FIRST)
                held.append(response)
            else:
                check(response.read(128) == (WORKER if name == "worker" else FIRST + DONE))
        else:
            raise ValueError()
        return response.status

    metrics["stage"] = 2
    stalled, held = [], []
    start = monotonic()
    elapsed = lambda: round((monotonic() - start) * 1000, 2)
    for i in range(SLOTS):
        sock = stack.enter_context(socket.socket(socket.AF_INET, socket.SOCK_STREAM))
        sock.settimeout(3)
        # Set these before connect so the SYN negotiates the tiny window.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1024)
        if hasattr(socket, "TCP_WINDOW_CLAMP"):
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_WINDOW_CLAMP, 1024)
        sock.connect((HOST, port))
        conn = stack.enter_context(closing(HTTPConnection(HOST, port, timeout=3)))
        conn.sock = sock
        send(conn, f"stall-{i}")
        stalled.append(sock)
    for event in started:
        check(event.wait(max(0, start + 4 - monotonic())))
    latest = monotonic()
    metrics.update(fill_ms=elapsed(), receive_buffer_bytes=max(
        s.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF) for s in stalled))
    pause_until(latest + .25)
    metrics["stage"] = 3
    metrics["initial_status"] = probe("initial")
    before = monotonic()
    metrics["worker_status"] = probe("worker")
    metrics["worker_ms"] = round((monotonic() - before) * 1000, 2)
    check(metrics["initial_status"] == 429 and not invalid.is_set())

    metrics["stage"] = 4
    pause_until(start + DEADLINE - .5)
    metrics.update(min_pending_bytes=min(map(queued, stalled)), min_sent_bytes=min(sent),
                   provider_writes_complete=sum(n == len(PAYLOAD) for n in sent))
    metrics["late_status"] = probe("late")
    metrics["late_ms"] = elapsed()
    # Distinguish lack of backpressure on this host from a recovery result.
    check(metrics["late_status"] == 429 and metrics["min_pending_bytes"] > 0
          and metrics["late_ms"] < DEADLINE * 1000 and not invalid.is_set())

    metrics["stage"] = 5
    pause_until(latest + DEADLINE + .25)
    metrics["replacement_start_ms"] = elapsed()
    try:
        for i in range(SLOTS):
            probe(f"hold-{i}")
        metrics.update(replacement_end_ms=elapsed(), reacquired=len(held),
                       overflow_status=probe("overflow"))
    finally:
        release.set()
    for response in held:
        check(response.read(128) == DONE)
    metrics["stage"] = 6
    metrics["fresh_status"] = probe("fresh")
    metrics["pending_after_bytes"] = min(map(queued, stalled))
    check(not invalid.is_set() and metrics["pending_after_bytes"] > 0 and proc.poll() is None)
    return int(not (metrics["worker_status"] == metrics["fresh_status"] == 200
                    and len(held) == SLOTS and metrics["overflow_status"] == 429))


def timeout(*_):
    raise TimeoutError()


if __name__ == "__main__":
    result = dict(stage=0, streams=SLOTS, payload_bytes=len(PAYLOAD), deadline_ms=DEADLINE * 1000)
    code = 2
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(60)
    try:
        binary, speech = (Path(arg).resolve(strict=True) for arg in sys.argv[1:])
        with tempfile.TemporaryDirectory() as home, ExitStack() as stack:
            code = run(binary, speech, Path(home), result, stack)
    except Exception:
        code = 2
    finally:
        signal.alarm(0)
    print(json.dumps(dict(result, exit=code), separators=(",", ":")), flush=True)
    raise SystemExit(code)
