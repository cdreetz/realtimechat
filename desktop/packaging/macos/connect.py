"""Keep a private Prime tunnel open for one Mac preview session."""
import argparse
from contextlib import ExitStack, suppress
import http.client
import json
import os
from pathlib import Path
import re
import select
import shlex
import signal
import socket
import subprocess
import sys
import time

APP = Path(__file__).resolve().parents[2] / "dist/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"
HOST = "127.0.0.1"
CLOSED = "The private tunnel closed. Restart the connection."
NO_MONITOR = "Cannot verify the private SSH process. Check the Prime CLI version and retry on macOS."
PRIVATE_VISION = {"prime-vision-small-en-v1": "small.en", "prime-vision-base-en-v1": "base.en"}
PROFILES = ("prime-small-en-v1", "prime-base-en-v1",
            "prime-hosted-small-en-v1", "prime-hosted-base-en-v1", *PRIVATE_VISION)


def known_profile(profile, model):
    if not isinstance(profile, str) or profile not in PROFILES:
        return None
    return profile if profile not in PRIVATE_VISION or model == "qwen" else None

# Fixed command for the Linux host. Check the same descriptor we read and
# never follow a token symlink or block opening a FIFO. No secret in argv.
READ_TOKEN = r"""
import os, re, stat, sys
path = os.path.join(os.environ["HOME"], "rt", "gateway.token")
fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
with os.fdopen(fd, "rb") as file:
    info = os.fstat(fd)
    if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o600):
        sys.exit(1)
    token = file.read(66)
if not re.fullmatch(rb"[0-9a-fA-F]{64}\n", token):
    sys.exit(1)
sys.stdout.buffer.write(token)
"""


class Failure(Exception):
    """All messages are fixed strings safe to show in a terminal."""


class Options(argparse.ArgumentParser):
    def error(self, message):
        raise Failure("Use connect.py SANDBOX_ID [--model qwen] [--server-tasks] [--check-only].")


def tunnel(sandbox):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    # The remote command starts only after SSH successfully binds the forward.
    command = "python3 -I -c " + shlex.quote(READ_TOKEN) + " && cat >/dev/null"
    # Ignore ambient forwards, multiplexed connections and backgrounding.
    args = ["prime", "--plain", "sandbox", "ssh", sandbox, "--", "-T",
            "-F", "none", "-o", "BatchMode=yes",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2", "-L", f"{HOST}:{port}:{HOST}:9041", command]
    process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    return process, port


def signal_pipe(cleanup, stop):
    # A signal between checking child state and blocking in select must wake us.
    # Install before either spawn. Restore the old wakeup fd before closing ours.
    reader, writer = os.pipe()
    cleanup.callback(os.close, reader)
    cleanup.callback(os.close, writer)
    os.set_blocking(writer, False)
    previous = signal.set_wakeup_fd(writer, warn_on_full_buffer=False)
    cleanup.callback(signal.set_wakeup_fd, previous)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        cleanup.callback(signal.signal, sig, signal.signal(sig, stop))
    previous = signal.signal(signal.SIGCHLD, lambda *_: None)
    cleanup.callback(signal.signal, signal.SIGCHLD, previous)
    return reader


def wait_for_event(process, events, timeout=None):
    ready, _, _ = select.select([process.stdout, events], [], [], timeout)
    if events in ready:
        os.read(events, 4096)
    return process.stdout in ready


def read_token(process, interrupted, events):
    deadline = time.monotonic() + 30
    data = b""
    while process.poll() is None:
        interrupted()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        if not wait_for_event(process, events, remaining):
            continue
        part = os.read(process.stdout.fileno(), 66 - len(data))
        if not part:
            break
        data += part
        if re.fullmatch(rb"[0-9a-fA-F]{64}\n", data):
            return data[:-1].decode("ascii")
        if len(data) >= 65 or b"\n" in data:
            break
    raise Failure("Check Prime SSH access and the gateway token file on the sandbox.")


def ssh_pid(process):
    # pgrep returns only PIDs. Require one direct ssh child in the private
    # process group created by start_new_session, without inspecting argv.
    leader = str(process.pid)
    result = subprocess.run(["/usr/bin/pgrep", "-P", leader, "-g", leader, "-x", "ssh"],
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.DEVNULL, timeout=3)
    if result.returncode or not re.fullmatch(rb"[1-9][0-9]{0,9}\n?", result.stdout):
        raise Failure(NO_MONITOR)
    return int(result.stdout)


def watch_ssh(process, events, cleanup):
    # Prime can keep stdout open while revoking its session after SSH exits.
    # Watch OpenSSH itself so we don't trust the old loopback port meanwhile.
    try:
        pid = ssh_pid(process)
        queue = select.kqueue()
        cleanup.callback(queue.close)
        queue.control([
            select.kevent(pid, filter=select.KQ_FILTER_PROC, flags=select.KQ_EV_ADD,
                          fflags=select.KQ_NOTE_EXIT),
            select.kevent(process.stdout.fileno(), filter=select.KQ_FILTER_READ, flags=select.KQ_EV_ADD),
            select.kevent(events, filter=select.KQ_FILTER_READ, flags=select.KQ_EV_ADD),
        ], 0, 0)
        if ssh_pid(process) != pid:
            raise Failure(NO_MONITOR)
    except (AttributeError, OSError, subprocess.SubprocessError):
        raise Failure(NO_MONITOR) from None

    def check(block=False):
        for event in queue.control(None, 3, None if block else 0):
            if event.filter != select.KQ_FILTER_READ or event.ident != events:
                raise Failure(CLOSED)
            # Keep signals pending until the loop is ready to handle them.
            if block:
                os.read(events, 4096)
    return check


def require_tunnel(process, monitor):
    # EOF or unexpected output means the SSH channel can no longer be trusted.
    if process.poll() is not None or select.select([process.stdout], [], [], 0)[0]:
        raise Failure(CLOSED)
    if monitor:
        monitor()


def health(process, monitor, port, key, model, server_tasks=False):
    client = http.client.HTTPConnection(HOST, port, timeout=5)
    try:
        client.connect()
        require_tunnel(process, monitor)
        client.request("GET", "/v1/health", headers={"Authorization": "Bearer " + key})
        response = client.getresponse()
        if response.status == 200:
            data = response.read(4097)
            if len(data) <= 4096:
                body = json.loads(data)
                if isinstance(body, dict) and body.get("status") == "ready" and body.get("model") == model:
                    if server_tasks and body.get("server_tasks") is not True:
                        raise Failure("Server tasks unavailable. Check the gateway configuration.")
                    return known_profile(body.get("profile"), model)
    except (ValueError, OSError, http.client.HTTPException):
        pass
    finally:
        client.close()
    raise Failure("The gateway is unavailable or the token or model did not match.")


def launch(port, key, model, server_tasks=False, profile=None):
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL") if k in os.environ}
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", RT_REMOTE_BASE_URL=f"http://{HOST}:{port}/v1",
               RT_REMOTE_API_KEY=key, RT_REMOTE_MODEL=model)
    # An omitted setting keeps the helper's default. Dropping an invalid
    # explicit value would silently enable online forecasts in remote mode.
    forecasts = os.environ.get("RT_FORECASTS")
    if forecasts is not None:
        env["RT_FORECASTS"] = "1" if forecasts == "1" else "0"
    if server_tasks:
        env["RT_REMOTE_TASKS"] = "server"
    if known_profile(profile, model):
        env["RT_REMOTE_PROFILE"] = profile
    return subprocess.Popen([str(APP)], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def close(process):
    if process is None:
        return
    if process.stdin:
        with suppress(BrokenPipeError):
            process.stdin.close()  # EOF releases the remote cat and its forward.
        try:
            # Allow Prime to revoke its ephemeral session and remove its key.
            process.wait(timeout=8)
            return
        except subprocess.TimeoutExpired:
            pass
        finally:
            process.stdout.close()
    if process.poll() is not None:
        return
    for sig, limit in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        with suppress(ProcessLookupError):
            os.killpg(process.pid, sig)
        try:
            process.wait(timeout=limit)
            return
        except subprocess.TimeoutExpired:
            continue
    print("Session shutdown timed out. Check the app and SSH session.", file=sys.stderr)


def main(argv, *, provisioned_profile=None):
    stopping = 0

    def stop(sig, _frame):
        nonlocal stopping
        stopping = stopping or 128 + sig

    def interrupted():
        if stopping:
            raise KeyboardInterrupt

    ssh = app = None
    cleanup = ExitStack()
    try:
        parser = Options(description=__doc__, allow_abbrev=False)
        parser.add_argument("sandbox")
        parser.add_argument("--model", default="qwen")
        parser.add_argument("--check-only", action="store_true")
        parser.add_argument("--server-tasks", action="store_true",
                            help="save tasks and results on the private server and keep working after disconnect")
        args = parser.parse_args(argv)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", args.sandbox):
            raise Failure("Invalid Prime sandbox ID.")
        if not re.fullmatch(r"[A-Za-z0-9_./:-]{1,128}", args.model):
            raise Failure("Invalid gateway model name.")
        if not args.check_only and (sys.platform != "darwin" or not APP.is_file()
                                    or APP.is_symlink() or not os.access(APP, os.X_OK)):
            raise Failure("Build the Mac application in desktop/dist before connecting.")

        events = signal_pipe(cleanup, stop)
        ssh, port = tunnel(args.sandbox)
        key = read_token(ssh, interrupted, events)
        monitor = watch_ssh(ssh, events, cleanup) if sys.platform == "darwin" else None
        interrupted()
        profile = health(ssh, monitor, port, key, args.model, args.server_tasks)
        require_tunnel(ssh, monitor)
        interrupted()
        if provisioned_profile is not None and profile != provisioned_profile:
            raise Failure("The new server did not confirm the expected voice models. Check the GPU archive.")
        if profile in PRIVATE_VISION:
            print(f"Private GPU · Whisper {PRIVATE_VISION[profile]} · Qwen3-1.7B Q8_0 · Piper LJSpeech medium\n"
                  "Qwen3-VL-4B-Instruct Q4_K_M handles reviewed screenshots only. "
                  "Preview never captures the screen.", flush=True)
        if args.check_only:
            print("Private gateway ready. Model matched.")
            return 0
        app = launch(port, key, args.model, args.server_tasks, profile)
        del key
        print("Connected in preview. Quit the app or press Control+C to disconnect.", flush=True)
        while True:
            interrupted()
            if app.poll() is not None:
                break
            require_tunnel(ssh, monitor)
            monitor(block=True)
        if app.returncode:
            raise Failure("The Mac application exited unexpectedly.")
        return 0
    except KeyboardInterrupt:
        return stopping or 130
    except Failure as error:
        print(error, file=sys.stderr)
    except Exception:
        # Child output, HTTP diagnostics and raw exceptions may contain secrets.
        print("Connection failed. Check the Prime CLI, sandbox and Mac app.", file=sys.stderr)
    finally:
        cleanup.callback(close, ssh)
        cleanup.callback(close, app)
        cleanup.close()
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
