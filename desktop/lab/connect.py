"""Connect the default Mac browser to a running private Prime Voice Lab."""
from contextlib import ExitStack
import base64
import http.client
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
import os
from pathlib import Path
from queue import Empty, Queue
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
from types import SimpleNamespace
import time

# Share the Mac launcher's SSH lifetime checks and cleanup, not its app launcher.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging" / "macos"))
import connect as transport

HOST = "127.0.0.1"
PRIME = Path.home() / ".local" / "bin" / "prime"
TARGET = Path(__file__).resolve().parents[1] / "target"
CLICK_APP = Path.home() / "Applications/Voice Lab Clicks.app"


CONTROLS_APP = CLICK_APP.with_name("Voice Lab Controls.app")
WINDOW_OPS = {"list_windows", "set_window_frame"}
INPUT_OPS = WINDOW_OPS | {"hotkey", "move", "click", "drag", "scroll", "press", "hold", "text", "release", "draw", "reset"}
DIMENSIONS = re.compile(rb"([1-9][0-9]{0,4})x([1-9][0-9]{0,4})")


def valid_size(size):
    return (isinstance(size, (tuple, list)) and len(size) == 2 and
            all(type(value) is int and 1 <= value <= 32768 for value in size))


def valid_dimensions(raw):
    size = DIMENSIONS.fullmatch(raw)
    return size is not None and valid_size(tuple(map(int, size.groups())))


def payload_data(payload):
    try:
        raw = base64.b64decode(payload, validate=True)
        if len(raw) <= 65536:
            data = json.loads(raw.decode("utf-8"))
            if isinstance(data, dict) and isinstance(data.get("op"), str) and data["op"] in INPUT_OPS:
                return data
    except (ValueError, RecursionError):
        pass
    return None


def indicator_event(action, status):
    """Only display dimensions, mouse locations and button state enter the menu pipe."""
    prefix = ""
    if "_screen" in action:
        size = action["_screen"]
        if not valid_size(size):
            return None
        prefix = f"screen {size[0]}x{size[1]} "
    op = action.get("op")
    if "button" in action and action["button"] not in ("left", "right", "middle"):
        return None
    if status == b"released":
        if op == "reset":
            return prefix + "hide"
        if op == "release" and "key" not in action:
            return prefix + "up " + action.get("button", "all")
    if op == "scroll" and status == b"posted":
        dx, dy = action.get("dx", 0), action.get("dy")
        if all(type(v) is int and abs(v) <= 10000 for v in (dx, dy)) and (dx or dy):
            # The helper dispatches the wheel at the physical cursor. Read
            # it on the Mac immediately at acknowledgement, even in a batch.
            return f"{prefix}scroll {dx} {dy}"
        return None
    if status != b"posted" or op not in ("click", "drag", "move"):
        return None
    event = prefix + ("down " + action.get("button", "left") if op == "drag" else op)
    if "x" not in action and "y" not in action:
        return event if op != "move" else None
    x, y = action.get("x"), action.get("y")
    if all(type(v) is int and 0 <= v <= 1000 for v in (x, y)):
        return f"{event} {x} {y}"
    return None


def write_line(sink, data):
    # Raw FIFO writes may complete only part of a long Unicode/drawing request.
    while data:
        n = sink.write(data)
        if not n or n < 0:
            raise OSError("Voice Lab helper pipe closed")
        data = data[n:]
    sink.flush()


def read_receipt(acks, stamp, window_op):
    # FIFOs can split a long Unicode window list across multiple reads. Bound
    # both time and memory, and never use a late receipt to confirm a new op.
    limit = 16_408 if window_op else 96
    deadline = time.monotonic() + 0.6
    buf = bytearray()
    while len(buf) < limit:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([acks], [], [], remaining)[0]:
            break
        chunk = os.read(acks.fileno(), limit - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
        if b"\n" in buf:
            if buf.count(b"\n") != 1 or buf[-1] != 10:
                break
            echoed, _, code = bytes(buf[:-1]).partition(b" ")
            if echoed == stamp:
                return code
            break
    return None


def controls_protocol(sink, acks):
    """Identify the running binary without a new grant or a test keystroke."""
    stamp = str(time.time_ns() // 1000).encode()
    write_line(sink, b"capabilities " + stamp + b"\n")
    reply = read_receipt(acks, stamp, False)
    if reply == b"protocol_2":
        return 2
    # Pre-window Controls.app answers unknown verbs with invalid_arguments.
    # Only this exact, correlated reply identifies a working legacy helper.
    if reply == b"invalid_arguments":
        return 1
    raise OSError("Unexpected Voice Lab Controls protocol response.")


def requires_controls_v2(command, action):
    op = action.get("op")
    return (command == b"authorize_windows" or op in WINDOW_OPS or op == "hotkey" or
            (op in ("press", "hold") and isinstance(action.get("key"), str)
             and re.fullmatch(r"f(?:[1-9]|1[0-2])", action["key"], re.I) is not None))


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
        self.send_header("Access-Control-Expose-Headers",
                         "X-Voice-Lab-Helper, X-Voice-Lab-Indicator, X-Voice-Lab-Protocol")
        if self.path == "/action" and self.server.controls is not None:
            self.send_header("X-Voice-Lab-Protocol", str(self.server.controls.protocol))
        if self.server.indicator:
            self.send_header("X-Voice-Lab-Indicator", "native")
        self.send_header("X-Voice-Lab-Helper", "VoiceLabControls" if self.path == "/action" else "VoiceLabClicks")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(status)))
        self.end_headers()
        if status:
            self.wfile.write(status)

    def do_POST(self):
        server = self.server
        length = self.headers.get("Content-Length", "")
        controls = self.path == "/action"
        if (self.path not in ("/mark", "/click", "/action") or self.headers.get("Origin") != server.origin
                or self.headers.get("Host") != f"{HOST}:{server.server_port}"
                or self.headers.get_content_type() != "text/plain"
                or "Transfer-Encoding" in self.headers or len(self.headers.get_all("Content-Length", [])) != 1
                or not re.fullmatch("[0-9]{1,5}", length) or int(length) > (87500 if controls else 128)):
            return self.send_error(403)
        body = self.rfile.read(int(length))
        match = re.fullmatch(rb"([a-f0-9]{64}) ([0-9]{16}) ([^\r\n]+)", body)
        if len(body) != int(length) or not match or not secrets.compare_digest(match[1], server.key):
            return self.send_error(403)
        command = match[3]
        # The browser can start/end a passive cursor and mark a vetoed
        # target. These commands never enter either input helper.
        passive = self.path == "/mark" and re.fullmatch(
            rb"(?:screen ([0-9]{1,5}x[0-9]{1,5}) )?(?:begin|end|blocked (?:[0-9]{1,3}|1000) (?:[0-9]{1,3}|1000))", command)
        scope = b""
        scoped_marker = self.path == "/mark" and command.startswith(b"screen ")
        cleanup = False
        action = {}
        if controls:
            if command.startswith((b"authorize ", b"authorize_windows ")):
                command, _, scope = command.partition(b" ")
                if not valid_dimensions(scope):
                    return self.send_error(403)
            if command not in (b"authorize", b"authorize_windows", b"status", b"capabilities"):
                action = payload_data(command)
                if action is None:
                    return self.send_error(403)
                cleanup = action["op"] in ("release", "reset")
                if not cleanup and "_screen" in action and not valid_size(action["_screen"]):
                    return self.send_error(403)
        elif passive:
            if passive[1] and not valid_dimensions(passive[1]):
                return self.send_error(403)
            cleanup = command.endswith(b"end")
        elif scoped_marker:
            size, _, marker = command[7:].partition(b" ")
            if not valid_dimensions(size) or not re.fullmatch(
                    rb"hide|point (?:[0-9]{1,3}|1000) (?:[0-9]{1,3}|1000)", marker):
                return self.send_error(403)
        elif not ((self.path == "/mark" and command == b"hide") or
                  (self.path == "/click" and command in (b"status", b"authorize")) or
                  re.fullmatch(rb"(?:[0-9]{1,3}|1000) (?:[0-9]{1,3}|1000)", command)):
            return self.send_error(403)
        elif self.path == "/click" and command not in (b"status", b"authorize"):
            x, y = map(int, command.split())
            action = dict(op="click", x=x, y=y)
        # Wall-clock sequence numbers survive lab reloads. Never resend clicks,
        # even if the helper's acknowledgement didn't reach the browser.
        stamp = int(match[2])
        age = time.time_ns() // 1000 - stamp
        native = self.path != "/mark"
        panel = self.path == "/mark" and server.panel is not None
        helper = server.markers if scoped_marker or panel or passive else server.controls if controls else server.clicks
        if helper is None:
            return self.reply(b"helper_unavailable")
        # Stop can queue behind an input whose receipt timed out. Still release
        # held input, without treating a stale action as new or replaying it.
        if stamp <= helper.last or age < -1000 or (age > 300_000 and not cleanup):
            return self.reply(b"click_expired")
        if controls and command == b"capabilities":
            # Read cached handshake metadata only. No native command, restart,
            # or change to input ordering and permissions on a browser probe.
            # An EOF or an unclaimed late reply means this pipe is unusable.
            try:
                if select.select([helper.acks], [], [], 0)[0]:
                    return self.reply(b"helper_unavailable")
            except (OSError, ValueError):
                return self.reply(b"helper_unavailable")
            return self.reply(b"ready" if helper.protocol == 2 else b"controls_update_required")
        helper.last = stamp
        if passive:
            if server.indicator:
                try:
                    server.indicator(command.decode("ascii"))
                    return self.reply(b"")
                except OSError:
                    server.indicator = None
            return self.reply(b"helper_unavailable")
        if panel:
            if not scoped_marker and command != b"hide":
                command = b"point " + command
            try:
                return self.reply(server.panel(match[2], command))
            except OSError:
                return self.reply(b"helper_unavailable")
        if scoped_marker:
            # A passive screen marker never enters either input helper.
            if server.indicator:
                try:
                    server.indicator(command.decode("ascii"))
                except OSError:
                    server.indicator = None
                else:
                    return self.reply(b"")
            return self.reply(b"helper_unavailable")
        stamp_out = match[2]
        if native and not cleanup:
            if select.select([self.connection], [], [], 0)[0]:
                return self.reply(b"click_cancelled")
        try:
            # macOS can invalidate an existing process when the user changes
            # a grant. Only a new, deliberate opt-in may reopen it. Never
            # retry a mouse event or refresh its timestamp.
            if command in (b"authorize", b"authorize_windows") and helper.restart is not None and (
                    helper.denied or select.select([helper.acks], [], [], 0)[0]):
                if controls:
                    helper.sink, helper.acks, _, helper.protocol = helper.restart()
                else:
                    helper.sink, helper.acks = helper.restart()
                if select.select([self.connection], [], [], 0)[0]:
                    return self.reply(b"click_cancelled")
                stamp_out = str(time.time_ns() // 1000).encode()
            if controls and helper.protocol < 2 and requires_controls_v2(command, action):
                return self.reply(b"controls_update_required")
            if native:
                if command in (b"status", b"authorize", b"authorize_windows"):
                    command += b" " + stamp_out + (b" " + scope if scope else b"")
                else:
                    command = (b"action " if controls else b"click ") + stamp_out + b" " + command
            write_line(helper.sink, command + b"\n")
            if not native:
                return self.reply(b"")
            # A stale reply after a timeout must never confirm a later click.
            window_op = action.get("op") in WINDOW_OPS
            code = read_receipt(helper.acks, stamp_out, window_op)
            if code is not None:
                if window_op and len(code) <= 16384 and re.fullmatch(rb"window [A-Za-z0-9+/]+={0,2}", code):
                    return self.reply(code)
                if code in (
                        b"posted", b"ready", b"accessibility_denied", b"multiple_displays", b"display_changed",
                        b"click_expired", b"click_failed", b"released", b"drawn", b"invalid_arguments",
                        b"input_busy", b"input_failed", b"draw_failed"):
                    helper.denied = code == b"accessibility_denied"
                    if server.indicator:
                        event = indicator_event(action, code)
                        if event:
                            try:
                                server.indicator(event)
                            except OSError:
                                # Losing a passive indicator must never invalidate a posted event.
                                server.indicator = None
                    return self.reply(code)
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        helper.denied = True
        self.reply(b"helper_unavailable")


def marker_endpoint(cleanup, port, sink, acks, *, restart=None, denied=False,
                    controls=None, restart_controls=None, indicator=None, panel=None):
    server = cleanup.enter_context(HTTPServer((HOST, 0), MarkerHandler))
    server.origin = f"http://{HOST}:{port}"
    server.key = secrets.token_hex(32).encode()
    server.indicator = indicator
    server.panel = panel
    server.markers = SimpleNamespace(last=0)
    server.clicks = SimpleNamespace(last=0, sink=sink, acks=acks, restart=restart, denied=denied) if sink else None
    server.controls = None
    if controls:
        output, receipts, state, protocol = controls
        server.controls = SimpleNamespace(last=0, sink=output, acks=receipts, restart=restart_controls,
                                          denied=state == b"accessibility_denied", protocol=protocol)
    Thread(target=server.serve_forever, daemon=True).start()
    cleanup.callback(server.shutdown)
    return b"." + str(server.server_port).encode() + b"." + server.key


def click_bridge(cleanup, app=CLICK_APP):
    identifier = "com.cdreetz.VoiceLabControls" if app == CONTROLS_APP else "com.cdreetz.VoiceLabClicks"
    # Launch Services gives the signed helper its own macOS privacy record.
    # Keep only anonymous pipe ends after the handshake. No extra listening port.
    if app.resolve() != app or not app.is_dir():
        raise OSError(f"Install {app.name} first.")
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "-R",
                    f'=identifier "{identifier}"', app],
                   check=True, timeout=3, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory(prefix="voice-lab-") as folder, ExitStack() as bootstrap:
        commands, replies = (Path(folder) / name for name in ("commands", "replies"))
        for path in (commands, replies):
            os.mkfifo(path, 0o600)
            bootstrap.callback(os.close, os.open(path, os.O_RDWR | os.O_NONBLOCK))
        sink = cleanup.enter_context(open(commands, "wb", buffering=0))
        acks = cleanup.enter_context(open(replies, "rb", buffering=0))
        subprocess.run(["/usr/bin/open", "-n", "-g", "--stdin", commands, "--stdout", replies,
                        "--stderr", "/dev/null", app, "--args", "--bridge"],
                       check=True, timeout=4, env={}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stamp = str(time.time_ns() // 1000).encode()
        sink.write(b"status " + stamp + b"\n")
        if not select.select([acks], [], [], 3)[0]:
            raise OSError(f"{app.name} did not start.")
        echoed, _, state = acks.readline(96).strip().partition(b" ")
        if echoed != stamp or state not in (b"ready", b"accessibility_denied", b"multiple_displays"):
            raise OSError("Unexpected helper permission response.")
        print(app.name, "permission check", state.decode(), flush=True)
        if app == CONTROLS_APP:
            return sink, acks, state, controls_protocol(sink, acks)
    return sink, acks, state


class PanelReceipts:
    """One synchronous HTTP handler, one menu reader. Ignore late acknowledgements."""
    def __init__(self):
        self.pending = {}

    def __call__(self, stamp, command):
        result = self.pending[stamp] = Queue()
        try:
            print("MARK", stamp.decode("ascii"), command.decode("ascii"), flush=True)
            return result.get(timeout=0.5)
        except Empty:
            return b"helper_timeout"
        finally:
            del self.pending[stamp]

    def receive(self, receipt):
        result = self.pending.get(receipt[:16])
        if result is not None:
            result.put({b"S": b"", b"N": b"multiple_displays"}.get(receipt[16:], b"helper_unconfirmed"))


def pointer(cleanup, port, panel=None):
    def attach(app):
        lifetime = cleanup.enter_context(ExitStack())

        def restart():
            lifetime.close()
            opened = click_bridge(lifetime, app)
            return opened if app == CONTROLS_APP else opened[:2]

        try:
            return click_bridge(lifetime, app), restart
        except (OSError, subprocess.SubprocessError):
            lifetime.close()
            print(app.name, "unavailable.", flush=True)
            return None, None

    clicks, restart = attach(CLICK_APP)
    controls, restart_controls = attach(CONTROLS_APP)
    if not clicks and not controls and panel is None:
        return b""
    sink, acks, state = clicks or (None, None, None)
    indicator = None
    if os.getenv("RT_LAB_INDICATOR") in ("1", "2") and os.getenv("RT_LAB_LAUNCHER") == "menu":
        indicator = lambda event: print("POINTER", event, flush=True)
    return marker_endpoint(cleanup, port, sink, acks, restart=restart,
                           denied=state == b"accessibility_denied", controls=controls,
                           restart_controls=restart_controls, indicator=indicator, panel=panel)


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


def local_port(preferred=48123):
    # A just-closed SSH connection can leave sockets in TIME_WAIT. Match
    # OpenSSH's bind flags so saved A/B settings survive an immediate restart.
    # A different live listener still forces a distinct origin.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((HOST, preferred))
        except OSError:
            sock.bind((HOST, 0))
        return sock.getsockname()[1]


def tunnel(sandbox):
    config = TARGET / "voice-lab-port"
    remote_port = int(config.read_text()) if config.is_file() else 8123
    if remote_port not in (8123, 8124, 8125):
        raise transport.Failure("Invalid Voice Lab port.")
    port = local_port()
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


def menu_events(control, writer, panel=None):
    """Wake the SSH monitor on a reopen request or when the menu app exits."""
    closed = Event()
    wakeup = os.dup(writer)

    def read():
        # The descriptor belongs to this thread. Closing the launcher's pipe
        # also releases the tunnel if the menu app exits unexpectedly.
        with os.fdopen(wakeup, "wb", buffering=0) as wake:
            try:
                while True:
                    command = control.read(1)
                    if command == b"R":
                        wake.write(b"R")
                    elif command == b"M" and panel is not None:
                        receipt = bytearray()
                        while len(receipt) < 17:
                            part = control.read(17 - len(receipt))
                            if not part:
                                return
                            receipt.extend(part)
                        panel.receive(bytes(receipt))
                    else:
                        break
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
    panel = PanelReceipts() if control is not None and os.getenv("RT_LAB_INDICATOR") == "2" else None
    closed = menu_events(control, writer, panel) if control is not None else None
    transport.require_tunnel(process, monitor)
    conn = http.client.HTTPConnection(HOST, port, timeout=6)
    try:
        conn.request("GET", "/")
        if conn.getresponse().status != 200:
            raise transport.Failure("Voice Lab is not ready on the sandbox.")
    finally:
        conn.close()
    transport.require_tunnel(process, monitor)
    url = f"http://{HOST}:{port}/#".encode("ascii") + line[:-1] + pointer(cleanup, port, panel)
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
