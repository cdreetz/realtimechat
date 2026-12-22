"""Connect the default Mac browser to a running private Prime Voice Lab."""
from contextlib import ExitStack
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import re
import secrets
import shlex
import signal
import socket
import subprocess
import sys
from threading import Thread

# Share the Mac launcher's SSH lifetime checks and cleanup, not its app launcher.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "macos"))
import connect as transport

HOST = "127.0.0.1"
PRIME = Path.home() / ".local" / "bin" / "prime"
TARGET = Path(__file__).resolve().parents[1] / "target"


class MarkerHandler(BaseHTTPRequestHandler):
    """A foreground launcher's one local operation. No input event support."""

    def setup(self):
        self.request.settimeout(1)
        super().setup()

    def log_message(self, *_):
        pass

    def do_POST(self):
        server = self.server
        length = self.headers.get("Content-Length", "")
        if (self.path != "/mark" or self.headers.get("Origin") != server.origin
                or self.headers.get("Host") != f"{HOST}:{server.server_port}"
                or self.headers.get_content_type() != "text/plain"
                or not re.fullmatch("[0-9]{1,2}", length)):
            return self.send_error(403)
        body = self.rfile.read(int(length))
        match = re.fullmatch(rb"([a-f0-9]{64}) ([0-9]{1,10}) (hide|(?:[0-9]{1,3}|1000) (?:[0-9]{1,3}|1000))", body)
        if not match or not secrets.compare_digest(match[1], server.key):
            return self.send_error(403)
        # A delayed network request cannot bring back a revoked mark.
        if int(match[2]) > server.last:
            server.last = int(match[2])
            try:
                server.sink.write(match[3] + b"\n")
                server.sink.flush()
            except (OSError, ValueError):
                return self.send_error(503)
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", server.origin)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()


def marker_endpoint(cleanup, port, sink):
    server = cleanup.enter_context(HTTPServer((HOST, 0), MarkerHandler))
    server.origin = f"http://{HOST}:{port}"
    server.key = secrets.token_hex(32).encode()
    server.last = 0
    server.sink = sink
    Thread(target=server.serve_forever, daemon=True).start()
    cleanup.callback(server.shutdown)
    return b"." + str(server.server_port).encode() + b"." + server.key


def pointer(cleanup, port):
    executable = TARGET / "voice-pointer"
    if not executable.is_file():
        return b""
    try:
        child = cleanup.enter_context(subprocess.Popen(
            [str(executable)], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL))
        return marker_endpoint(cleanup, port, child.stdin)
    except OSError:
        print("Using in-page markers only.", flush=True)
        return b""

# Run inside the sandbox. Emit one bounded line, never the contents of any
# unexpected file. The remote cat then holds the channel until stdin closes.
READ_TOKEN = r"""
import os, re, stat, sys
fd = os.open("/root/.rt-lab-token", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, "rb") as f:
    info = os.fstat(fd)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != 0:
        sys.exit(1)
    token = f.read(66)
if not re.fullmatch(rb"[0-9a-f]{64}\n?", token):
    sys.exit(1)
sys.stdout.buffer.write(token[:64] + b"\n")
"""

# Launch Services receives the URL in memory, never in a process argument.
OPEN_URL = """
ObjC.import('AppKit');
const data = $.NSFileHandle.fileHandleWithStandardInput.readDataToEndOfFile;
const text = $.NSString.alloc.initWithDataEncoding(data, $.NSUTF8StringEncoding);
if (!$.NSWorkspace.sharedWorkspace.openURL($.NSURL.URLWithString(text))) {
    throw Error('Browser unavailable');
}
"""


def tunnel(sandbox):
    config = TARGET / "voice-lab-port"
    remote_port = int(config.read_text()) if config.is_file() else 8123
    if remote_port not in (8123, 8124):
        raise transport.Failure("Invalid Voice Lab port.")
    with socket.socket() as sock:
        # Keep the browser origin stable for locally saved A/B settings.
        # A second session must not attach to an existing listener.
        try:
            sock.bind((HOST, 48123))
        except OSError:
            sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    remote = "python3 -I -c " + shlex.quote(READ_TOKEN) + " && cat >/dev/null"
    args = [str(PRIME), "--plain", "sandbox", "ssh", sandbox, "--", "-T",
            "-F", "none", "-o", "BatchMode=yes", "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=2",
            "-L", f"{HOST}:{port}:{HOST}:{remote_port}", remote]
    process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    return process, port


def open_lab(process, port, cleanup):
    def expired(*_):
        raise transport.Failure("Prime did not respond. Check the sandbox and SSH access.")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(30)
    try:
        line = process.stdout.readline(66)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    if not re.fullmatch(rb"[0-9a-f]{64}\n", line):
        raise transport.Failure("Check Prime SSH access and the Voice Lab token on the sandbox.")
    # Prime starts OpenSSH after provisioning. The line confirms the child
    # exists and the forward was bound before we subscribe to exit events.
    reader, writer = os.pipe()
    cleanup.callback(os.close, reader)
    cleanup.callback(os.close, writer)
    monitor = transport.watch_ssh(process, reader, cleanup)
    transport.require_tunnel(process, monitor)
    conn = http.client.HTTPConnection(HOST, port, timeout=6)
    try:
        conn.request("GET", "/")
        if conn.getresponse().status != 200:
            raise transport.Failure("Voice Lab is not ready on the sandbox.")
    finally:
        conn.close()
    transport.require_tunnel(process, monitor)
    url = f"http://{HOST}:{port}/#".encode("ascii") + line[:-1] + pointer(cleanup, port)
    subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", OPEN_URL],
                   input=url, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, timeout=10)
    return monitor


def main(args):
    if len(args) != 1 or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", args[0]):
        print("Invalid Voice Lab sandbox ID.", file=sys.stderr)
        return 1

    def stop(*_):
        raise KeyboardInterrupt

    try:
        with ExitStack() as cleanup:
            for sig in (signal.SIGHUP, signal.SIGTERM):
                cleanup.callback(signal.signal, sig, signal.signal(sig, stop))
            print("Connecting to Voice Lab…", flush=True)
            process, port = tunnel(args[0])
            cleanup.callback(transport.close, process)
            monitor = open_lab(process, port, cleanup)
            print("Voice Lab opened. Keep this window open. Press Control+C to disconnect.", flush=True)
            monitor(block=True)
    except KeyboardInterrupt:
        print("\nVoice Lab disconnected.")
        return 0
    except transport.Failure as error:
        print(error, file=sys.stderr)
    except Exception:
        # Never display browser, HTTP, or child diagnostics containing private values.
        print("Connection failed. Check Prime, the Voice Lab server and the default browser.",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
