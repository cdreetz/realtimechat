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


def read_token(name="RT_GATEWAY_TOKEN_FILE"):
    # Inspect the same file descriptor we read. Never follow a symlink or
    # block indefinitely opening a FIFO in place of the private token.
    try:
        path = os.environ[name]
        if not os.path.isabs(path):
            raise ConfigurationError(f"Set {name} to an absolute path.")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            info = os.fstat(file.fileno())
            if (stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                    and stat.S_IMODE(info.st_mode) in (0o400, 0o600)):
                token = file.read(4100).removesuffix(b"\n").removesuffix(b"\r")
                if re.fullmatch(rb"[!-~]{16,4096}", token):
                    return token.decode("ascii")
    except (KeyError, OSError):
        pass
    raise ConfigurationError(f"Set {name} to a private, owner-only token file.")


def hosted_planner(token):
    """Enable external foreground requests only via an explicit model and key file."""
    if any(name in os.environ for name in ("RT_CHAT_BASE_URL", "RT_CHAT_API_KEY",
                                           "RT_WORKER_BASE_URL", "RT_WORKER_API_KEY",
                                           "RT_WORKER_MODEL")):
        raise ConfigurationError("Remove upstream overrides before using the managed service.")
    model = os.environ.get("RT_PRIME_CHAT_MODEL")
    if model is None:
        if "RT_PRIME_API_KEY_FILE" in os.environ or "RT_PRIME_TEAM_ID" in os.environ:
            raise ConfigurationError("Set RT_PRIME_CHAT_MODEL or remove Prime planner settings.")
        return {}
    if "RT_CHAT_MODEL" in os.environ:
        raise ConfigurationError("Use RT_PRIME_CHAT_MODEL alone for the hosted planner.")
    if not re.fullmatch(r"[a-zA-Z0-9._/:-]{1,128}", model):
        raise ConfigurationError("Invalid RT_PRIME_CHAT_MODEL.")
    key = read_token("RT_PRIME_API_KEY_FILE")
    if secrets.compare_digest(key, token):
        raise ConfigurationError("Use a different credential for Prime Inference.")
    config = {
        "RT_CHAT_MODEL": model, "RT_CHAT_API_KEY": key,
        "RT_CHAT_BASE_URL": "https://api.pinference.ai/api/v1",
    }
    if "RT_PRIME_TEAM_ID" in os.environ:
        team = os.environ["RT_PRIME_TEAM_ID"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", team):
            raise ConfigurationError("Invalid RT_PRIME_TEAM_ID.")
        config["RT_PRIME_TEAM_ID"] = team
    return config


def profile_args(variant, hosted):
    """Only bootstrap supplies a verified variant. Neither filenames nor a
    chat alias identify weights in an ordinary serve.sh deployment."""
    if variant is None:
        return []
    profiles = {
        "small.en": ("prime-small-en-v1", "prime-hosted-small-en-v1"),
        "base.en": ("prime-base-en-v1", "prime-hosted-base-en-v1"),
    }
    if variant not in profiles:
        raise ConfigurationError("Invalid bundled speech variant.")
    # Verify the supervisor still owns bootstrap's runtime directory and
    # that no model or executable path was redirected after verification.
    state = (Path.home() / "rt").resolve()
    try:
        if not os.path.samefile(9, state):
            return []
    except OSError:
        return []
    expected = {
        "RT_GATEWAY_BIN": Path.cwd() / "bin/rt-gateway",
        "RT_LLAMA_SERVER": Path.cwd() / "bin/llama-server",
        "RT_GGUF_MODEL": state / "models/Qwen3-1.7B-Q8_0.gguf",
        "RT_WHISPER_MODEL": state / f"models/ggml-{variant}.bin",
        "RT_PIPER_PYTHON": state / "voice/bin/python",
        "RT_PIPER_MODEL": state / "models/en_US-ljspeech-medium.onnx",
    }
    if "RT_CHAT_MODEL" in os.environ or any(os.environ.get(k) != str(v) for k, v in expected.items()):
        return []
    local, remote = profiles[variant]
    return ["--managed-profile", remote if hosted else local]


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


def run(variant=None):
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
    hosted = hosted_planner(token)
    profile = profile_args(variant, hosted)
    alias = os.environ.get("RT_CHAT_MODEL", "qwen")
    if not re.fullmatch(r"[\w./:-]{1,128}", alias, re.ASCII):
        raise ConfigurationError("Invalid RT_CHAT_MODEL.")
    gateway_env = {
        "RT_REQUIRE_CUDA": "1", "RT_GATEWAY_TOKEN": token,
        "RT_GATEWAY_PORT": os.environ.get("RT_GATEWAY_PORT", "9041"),
        "RT_WHISPER_MODEL": setting("RT_WHISPER_MODEL"),
        "RT_PIPER_PYTHON": setting("RT_PIPER_PYTHON", executable=True),
        "RT_PIPER_MODEL": voice,
        **hosted,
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
                # Keep the durable worker's endpoint, alias and model private
                # even when foreground completions use Prime Inference.
                if hosted and role == "chat":
                    continue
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
                launch("gateway", [gateway, *profile], gateway_env)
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
        if len(sys.argv) == 1:
            sys.exit(run())
        if len(sys.argv) != 3 or sys.argv[1] != "--verified-weights":
            raise ConfigurationError("Use bootstrap.sh or serve.sh to start inference.")
        sys.exit(run(sys.argv[2]))
    except ConfigurationError as error:
        sys.exit(str(error))
    except (OSError, ValueError):
        sys.exit("Check inference paths, permissions and available temporary storage.")
