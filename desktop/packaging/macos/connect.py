"""Keep a private Prime tunnel open for one Mac preview session."""
import argparse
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
        raise Failure("Use connect.py SANDBOX_ID [--model qwen] [--check-only].")


def tunnel(sandbox):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    # The remote command starts only after SSH successfully binds the forward.
    command = "python3 -I -c " + shlex.quote(READ_TOKEN) + " && cat >/dev/null"
    args = ["prime", "--plain", "sandbox", "ssh", sandbox, "--", "-T",
            "-o", "ExitOnForwardFailure=yes", "-o", "ServerAliveInterval=5",
            "-o", "ServerAliveCountMax=2", "-L", f"{HOST}:{port}:{HOST}:9041", command]
    process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL, start_new_session=True)
    return process, port


def read_token(process, interrupted):
    deadline = time.monotonic() + 30
    data = b""
    while time.monotonic() < deadline and process.poll() is None:
        interrupted()
        if not select.select([process.stdout], [], [], 0.1)[0]:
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


def require_tunnel(process):
    # EOF or unexpected output means the SSH channel can no longer be trusted.
    if process.poll() is not None or select.select([process.stdout], [], [], 0)[0]:
        raise Failure("The private tunnel closed. Restart the connection.")


def health(process, port, key, model):
    client = http.client.HTTPConnection(HOST, port, timeout=5)
    try:
        client.connect()
        require_tunnel(process)
        client.request("GET", "/v1/health", headers={"Authorization": "Bearer " + key})
        response = client.getresponse()
        if response.status == 200:
            data = response.read(4097)
            if len(data) <= 4096:
                body = json.loads(data)
                if isinstance(body, dict) and body.get("status") == "ready" and body.get("model") == model:
                    return
    except (ValueError, OSError, http.client.HTTPException):
        pass
    finally:
        client.close()
    raise Failure("The gateway is unavailable or the token or model did not match.")


def launch(port, key, model):
    env = {k: os.environ[k] for k in ("HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL") if k in os.environ}
    env.update(PATH="/usr/bin:/bin:/usr/sbin:/sbin", RT_REMOTE_BASE_URL=f"http://{HOST}:{port}/v1",
               RT_REMOTE_API_KEY=key, RT_REMOTE_MODEL=model)
    return subprocess.Popen([str(APP)], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def close(process):
    if process is None:
        return
    if process.stdin:
        process.stdin.close()  # EOF releases the remote cat and its forward.
        try:
            process.wait(timeout=0.5)
            return
        except subprocess.TimeoutExpired:
            pass
        finally:
            process.stdout.close()
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=3)
        except ProcessLookupError:
            process.wait()
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()


def main(argv):
    stopping = 0

    def stop(sig, _frame):
        nonlocal stopping
        stopping = stopping or 128 + sig

    def interrupted():
        if stopping:
            raise KeyboardInterrupt

    ssh = app = None
    previous = {}
    try:
        parser = Options(description=__doc__, allow_abbrev=False)
        parser.add_argument("sandbox")
        parser.add_argument("--model", default="qwen")
        parser.add_argument("--check-only", action="store_true")
        args = parser.parse_args(argv)
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", args.sandbox):
            raise Failure("Invalid Prime sandbox ID.")
        if not re.fullmatch(r"[A-Za-z0-9_./:-]{1,128}", args.model):
            raise Failure("Invalid gateway model name.")
        if not args.check_only and (sys.platform != "darwin" or not APP.is_file()
                                    or APP.is_symlink() or not os.access(APP, os.X_OK)):
            raise Failure("Build the Mac application in desktop/dist before connecting.")

        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            previous[sig] = signal.signal(sig, stop)
        ssh, port = tunnel(args.sandbox)
        key = read_token(ssh, interrupted)
        interrupted()
        health(ssh, port, key, args.model)
        require_tunnel(ssh)
        interrupted()
        if args.check_only:
            print("Private gateway ready. Model matched.")
            return 0
        app = launch(port, key, args.model)
        del key
        print("Connected in preview. Quit the app or press Control+C to disconnect.", flush=True)
        while app.poll() is None:
            interrupted()
            require_tunnel(ssh)
            time.sleep(0.1)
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
        try:
            close(app)
        finally:
            close(ssh)
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
