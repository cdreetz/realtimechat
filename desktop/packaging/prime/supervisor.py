"""Run the private inference stack as one supervised Linux service."""
import ctypes
import os
from pathlib import Path
import re
import secrets
import signal
import stat
import subprocess
import sys
import tempfile
import time


class ConfigurationError(Exception):
    """Only static diagnostics and public setting names belong here."""


def setting(name, default="", executable=False):
    path = Path(os.environ.get(name, default))
    if not path.is_absolute() or not path.is_file() or not path.stat().st_size:
        raise ConfigurationError(f"Set {name} to an absolute, nonempty file.")
    if executable and not os.access(path, os.X_OK):
        raise ConfigurationError(f"Check execute permission for {name}.")
    return str(path)


def read_token():
    # Inspect the same file descriptor we read. Never follow a symlink or
    # block indefinitely opening a FIFO in place of the private token.
    try:
        fd = os.open(os.environ["RT_GATEWAY_TOKEN_FILE"], os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                    and stat.S_IMODE(info.st_mode) in (0o400, 0o600)):
                token = file.read(4100).removesuffix(b"\n").removesuffix(b"\r")
                if re.fullmatch(rb"[!-~]{16,4096}", token):
                    return token.decode("ascii")
    except (KeyError, OSError):
        pass
    raise ConfigurationError("Set RT_GATEWAY_TOKEN_FILE to a private, owner-only token file.")


def reaped(children, timeout):
    deadline = time.monotonic() + timeout
    while True:
        # Let Popen collect its own statuses before reaping adopted children,
        # such as Piper after a gateway crash during a long inference.
        if all(proc.poll() is not None for proc in children.values()):
            try:
                while os.waitpid(-1, os.WNOHANG)[0]:
                    pass
            except ChildProcessError:
                return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.025)


def shutdown(children):
    for sig, seconds in ((signal.SIGTERM, 3), (signal.SIGKILL, 2)):
        for proc in children.values():
            # The session leader may already have died, leaving descendants.
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        if reaped(children, seconds):
            return
    print("Timed out reaping inference workers.", file=sys.stderr)


def run():
    if sys.platform != "linux":
        raise ConfigurationError("Use a Linux NVIDIA inference host.")
    os.umask(0o077)
    stopping = 0

    def stop(signum, _frame):
        nonlocal stopping
        # Do not raise while spawning a child, before its PID is registered.
        stopping = stopping or 128 + signum

    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, stop)
    # PR_SET_CHILD_SUBREAPER makes this process responsible for collecting
    # orphaned grandchildren, even in containers whose PID 1 does not reap.
    if ctypes.CDLL(None).prctl(36, 1, 0, 0, 0) != 0:
        raise ConfigurationError("Linux process supervision is unavailable.")

    gateway = setting("RT_GATEWAY_BIN", Path.cwd() / "target/release/rt-gateway", executable=True)
    llama = setting("RT_LLAMA_SERVER", executable=True)
    model = setting("RT_GGUF_MODEL")
    voice = setting("RT_PIPER_MODEL")
    config = Path(voice + ".json")
    if not config.is_file() or not config.stat().st_size:
        raise ConfigurationError("Missing adjacent Piper .json configuration.")
    token = read_token()
    alias = os.environ.get("RT_CHAT_MODEL", "qwen")
    if not re.fullmatch(r"[\w./:-]{1,128}", alias, re.ASCII):
        raise ConfigurationError("Invalid RT_CHAT_MODEL.")
    gateway_env = {
        "RT_REQUIRE_CUDA": "1", "RT_GATEWAY_TOKEN": token,
        "RT_GATEWAY_PORT": os.environ.get("RT_GATEWAY_PORT", "9041"),
        "RT_WHISPER_MODEL": setting("RT_WHISPER_MODEL"),
        "RT_PIPER_PYTHON": setting("RT_PIPER_PYTHON", executable=True),
        "RT_PIPER_MODEL": voice,
    }
    if "RT_GATEWAY_STATE_DIR" in os.environ:
        directory = os.environ["RT_GATEWAY_STATE_DIR"]
        if not os.path.isabs(directory):
            raise ConfigurationError("RT_GATEWAY_STATE_DIR must be absolute.")
        gateway_env["RT_GATEWAY_STATE_DIR"] = directory
    common = {
        "PATH": "/usr/local/cuda/bin:/usr/bin:/bin", "LANG": "C",
        "LD_LIBRARY_PATH": os.environ.get("LD_LIBRARY_PATH", ""),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
    }
    children = {}
    with tempfile.TemporaryDirectory(prefix="rt-inference-") as state:
        def launch(role, argv, extra):
            home = Path(state) / role
            home.mkdir()
            env = dict(common, HOME=str(home), TMPDIR=str(home), **extra)
            try:
                # Never relay child diagnostics, which can contain prompts,
                # paths and credentials. Report only the role and exit status.
                children[role] = subprocess.Popen(
                    argv, env=env, start_new_session=True, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
            except OSError:
                raise ConfigurationError(f"Failed to launch {role}.") from None

        try:
            for role, port, threads, slots, context in (
                ("chat", 8087, 4, 3, 16384), ("worker", 8088, 2, 2, 8192)
            ):
                if stopping:
                    return stopping
                key = secrets.token_hex(32)
                keyfile = Path(state) / (role + ".key")
                keyfile.write_text(key + "\n", encoding="ascii")
                prefix = "RT_" + role.upper()
                gateway_env[prefix + "_API_KEY"] = key
                gateway_env[prefix + "_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
                gateway_env[prefix + "_MODEL"] = alias
                # Discourage runaway repetition in two-pass background drafts.
                # Keep the foreground tool planner on its tested defaults.
                sampling = (["--temp", "0.35", "--repeat-penalty", "1.08", "--repeat-last-n", "128"]
                            if role == "worker" else [])
                launch(role, [
                    llama, "--host", "127.0.0.1", "--port", str(port),
                    "--api-key-file", str(keyfile), "--model", model, "--alias", alias,
                    "--device", "CUDA0", "--n-gpu-layers", "999", "--threads", str(threads),
                    "--threads-batch", str(threads), "--parallel", str(slots), "--ctx-size", str(context),
                    "--jinja", "--reasoning", "off", "--no-ui", "--no-slots",
                    "--load-mode", "none", "--log-verbosity", "2", *sampling,
                ], {})
            if not stopping:
                launch("gateway", [gateway], gateway_env)
            while not stopping:
                for role, proc in children.items():
                    code = proc.poll()
                    if code is not None:
                        print(f"{role} exited with status {code}. Stopping inference.", file=sys.stderr)
                        return 1
                time.sleep(0.1)
            return stopping
        finally:
            shutdown(children)


if __name__ == "__main__":
    try:
        sys.exit(run())
    except ConfigurationError as error:
        sys.exit(str(error))
    except (OSError, ValueError):
        sys.exit("Check inference paths, permissions and available temporary storage.")
