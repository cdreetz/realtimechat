"""Connect the default Mac browser to a running private Prime Voice Lab."""
from contextlib import ExitStack
import http.client
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
from threading import Event, Thread
import time

# Share the Mac launcher's SSH lifetime checks and cleanup, not its app launcher.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "macos"))
import connect as transport

HOST = "127.0.0.1"
PRIME = Path.home() / ".local" / "bin" / "prime"
TARGET = Path(__file__).resolve().parents[1] / "target"
CLICK_APP = Path.home() / "Applications/Voice Lab Clicks.app"


class MarkerHandler(BaseHTTPRequestHandler):
    """A foreground launcher's loopback display helper, one operation at a time."""

    def setup(self):
        self.request.settimeout(1)
        super().setup()

    def log_message(self, *_):
        pass

    def reply(self, status):
        self.send_response(200 if status else 204)
        self.send_header("Access-Control-Allow-Origin", self.server.origin)
        self.send_header("Access-Control-Expose-Headers", "X-Voice-Lab-Helper")
        self.send_header("X-Voice-Lab-Helper", "VoiceLabClicks")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(status)))
        self.end_headers()
        if status:
            self.wfile.write(status)

    def do_POST(self):
        server = self.server
        length = self.headers.get("Content-Length", "")
        if (self.path not in ("/mark", "/click") or self.headers.get("Origin") != server.origin
                or self.headers.get("Host") != f"{HOST}:{server.server_port}"
                or self.headers.get_content_type() != "text/plain"
                or "Transfer-Encoding" in self.headers or not re.fullmatch("[0-9]{1,2}", length)):
            return self.send_error(403)
        body = self.rfile.read(int(length))
        match = re.fullmatch(rb"([a-f0-9]{64}) ([0-9]{16}) (hide|status|authorize|(?:[0-9]{1,3}|1000) (?:[0-9]{1,3}|1000))", body)
        if (not match or not secrets.compare_digest(match[1], server.key)
                or (self.path == "/mark" and match[3] in (b"status", b"authorize"))
                or (self.path == "/click" and match[3] == b"hide")):
            return self.send_error(403)
        # Wall-clock sequence numbers survive lab reloads. Never resend clicks,
        # even if the helper's acknowledgement didn't reach the browser.
        stamp = int(match[2])
        age = time.time_ns() // 1000 - stamp
        if stamp <= server.last or age < -1000 or age > 300_000:
            return self.reply(b"click_expired")
        server.last = stamp
        native = self.path == "/click"
        command = match[3]
        stamp_out = match[2]
        if native:
            if select.select([self.connection], [], [], 0)[0]:
                return self.reply(b"click_cancelled")
        try:
            # macOS can invalidate an existing process when the user changes
            # a grant. Only a new, deliberate opt-in may reopen it. Never
            # retry a mouse event or refresh its timestamp.
            if command == b"authorize" and server.restart is not None and (
                    server.denied or select.select([server.acks], [], [], 0)[0]):
                server.sink, server.acks = server.restart()
                if select.select([self.connection], [], [], 0)[0]:
                    return self.reply(b"click_cancelled")
                stamp_out = str(time.time_ns() // 1000).encode()
            if native:
                command = (command + b" " + stamp_out if command in (b"status", b"authorize")
                           else b"click " + stamp_out + b" " + command)
            server.sink.write(command + b"\n")
            server.sink.flush()
            if not native:
                return self.reply(b"")
            # A stale reply after a timeout must never confirm a later click.
            if select.select([server.acks], [], [], 0.6)[0]:
                stamp_back, _, code = os.read(server.acks.fileno(), 96).strip().partition(b" ")
                if stamp_back == stamp_out and code in (
                        b"posted", b"ready", b"accessibility_denied", b"multiple_displays",
                        b"click_expired", b"click_failed"):
                    server.denied = code == b"accessibility_denied"
                    return self.reply(code)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        server.denied = True
        self.reply(b"helper_unavailable")


def marker_endpoint(cleanup, port, sink, acks, *, restart=None, denied=False):
    server = cleanup.enter_context(HTTPServer((HOST, 0), MarkerHandler))
    server.origin = f"http://{HOST}:{port}"
    server.key = secrets.token_hex(32).encode()
    server.last = 0
    server.sink = sink
    server.acks = acks
    server.restart = restart
    server.denied = denied
    Thread(target=server.serve_forever, daemon=True).start()
    cleanup.callback(server.shutdown)
    return b"." + str(server.server_port).encode() + b"." + server.key


def click_bridge(cleanup):
    # Launch Services gives the signed helper its own macOS privacy record.
    # Keep only anonymous pipe ends after the handshake. No extra listening port.
    if CLICK_APP.resolve() != CLICK_APP or not CLICK_APP.is_dir():
        raise OSError("Install Voice Lab Clicks first.")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "-R",
                    '=identifier "com.cdreetz.VoiceLabClicks"', CLICK_APP],
                   check=True, timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory(prefix="voice-lab-") as folder, ExitStack() as bootstrap:
        commands, replies = (Path(folder) / name for name in ("commands", "replies"))
        for path in (commands, replies):
            os.mkfifo(path, 0o600)
            bootstrap.callback(os.close, os.open(path, os.O_RDWR | os.O_NONBLOCK))
        sink = cleanup.enter_context(open(commands, "wb", buffering=0))
        acks = cleanup.enter_context(open(replies, "rb", buffering=0))
        subprocess.run(["/usr/bin/open", "-n", "-g", "--stdin", commands, "--stdout", replies,
                        "--stderr", "/dev/null", CLICK_APP, "--args", "--bridge"],
                       check=True, timeout=4, env={}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stamp = str(time.time_ns() // 1000).encode()
        sink.write(b"status " + stamp + b"\n")
        if not select.select([acks], [], [], 3)[0]:
            raise OSError("Voice Lab Clicks did not start.")
        echoed, _, state = acks.readline(96).strip().partition(b" ")
        if echoed != stamp or state not in (b"ready", b"accessibility_denied", b"multiple_displays"):
            raise OSError("Unexpected click permission response.")
        print("Voice Lab Clicks.app permission check", state.decode(), flush=True)
    return sink, acks, state


def pointer(cleanup, port):
    lifetime = cleanup.enter_context(ExitStack())

    def restart():
        lifetime.close()
        return click_bridge(lifetime)[:2]

    try:
        sink, acks, state = click_bridge(lifetime)
        return marker_endpoint(cleanup, port, sink, acks, restart=restart,
                               denied=state == b"accessibility_denied")
    except (OSError, subprocess.SubprocessError):
        lifetime.close()
        print("Voice Lab Clicks.app unavailable. Using in-page markers only.", flush=True)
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


def browser(url):
    subprocess.run(["/usr/bin/osascript", "-l", "JavaScript", "-e", OPEN_URL],
                   input=url, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   check=True, timeout=10)


def menu_events(control, writer):
    """Wake the SSH monitor on a reopen request or when the menu app exits."""
    closed = Event()
    wakeup = os.dup(writer)

    def read():
        # The descriptor belongs to this thread. Closing the launcher's pipe
        # also releases the tunnel if the menu app exits unexpectedly.
        with os.fdopen(wakeup, "wb", buffering=0) as wake:
            try:
                while control.read(1) == b"R":
                    wake.write(b"R")
            except OSError:
                pass
            finally:
                closed.set()
                try:
                    wake.write(b"Q")
                except OSError:
                    pass

    Thread(target=read, daemon=True).start()
    return closed


def open_lab(process, port, cleanup, control=None):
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
    closed = menu_events(control, writer) if control is not None else None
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
    while closed is None or not closed.is_set():
        transport.require_tunnel(process, monitor)
        browser(url)
        if closed is None:
            print(f"Voice Lab opened on 127.0.0.1:{port}. Keep this window open. Press Control+C to disconnect.", flush=True)
        else:
            print(f"READY {port}", flush=True)
        monitor(block=True)
        if closed is None:
            break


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
            control = sys.stdin.buffer.raw if os.getenv("RT_LAB_LAUNCHER") == "menu" else None
            open_lab(process, port, cleanup, control)
            return 0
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
