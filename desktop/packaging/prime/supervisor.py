"""Run the private inference stack as one supervised Linux service."""
import asyncio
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


# Includes cold CUDA initialization and the gateway's 90 s worker wait.
# Installation and weight verification happen before the supervisor starts.
STARTUP_SECONDS = 180
PROBE_SECONDS = 2
PROBE_INTERVAL = 5
MAX_MISSES = 3
VISION_GGUF = "Qwen3VL-4B-Instruct-Q4_K_M.gguf"
VISION_PROJECTOR = "mmproj-Qwen3VL-4B-Instruct-F16.gguf"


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


def private_vision(variant):
    if any(name.startswith("RT_VISION_") for name in os.environ):
        raise ConfigurationError("Remove vision upstream overrides from the managed service.")
    mode = os.environ.get("RT_PRIVATE_VISION", "0")
    if mode not in ("0", "1"):
        raise ConfigurationError("Set RT_PRIVATE_VISION to 0 or 1.")
    if mode == "0":
        return False
    if variant is None or any(name in os.environ for name in (
            "RT_PRIME_CHAT_MODEL", "RT_PRIME_API_KEY_FILE", "RT_PRIME_TEAM_ID", "RT_CHAT_MODEL")):
        raise ConfigurationError("Private vision requires bootstrap and the bundled private planner.")
    return True


def profile_args(variant, hosted, vision):
    """Only bootstrap supplies a verified variant. Neither filenames nor a
    chat alias identify weights in an ordinary serve.sh deployment."""
    if variant is None:
        return []
    profiles = {
        "small.en": ("prime-small-en-v1", "prime-hosted-small-en-v1", "prime-vision-small-en-v1"),
        "base.en": ("prime-base-en-v1", "prime-hosted-base-en-v1", "prime-vision-base-en-v1"),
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
    local, remote, visual = profiles[variant]
    return ["--managed-profile", visual if vision else remote if hosted else local]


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


async def probe(role, port):
    # Probe only local HTTP responsiveness. The gateway's authentication
    # middleware returns 401 before looking up any local or hosted models.
    # Never send a credential, follow a redirect, or use a proxy here.
    path, status = ("/v1/health", b"401") if role == "gateway" else ("/health", b"200")
    reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=4096)
    try:
        writer.write((f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                      "Connection: close\r\n\r\n").encode("ascii"))
        await writer.drain()
        headers = await reader.readuntil(b"\r\n\r\n")
        line = headers.split(b"\r\n", 1)[0].split(b" ", 2)
        return len(line) >= 2 and line[0] in (b"HTTP/1.0", b"HTTP/1.1") and line[1] == status
    finally:
        writer.close()


async def watchdog(role, port):
    deadline = time.monotonic() + STARTUP_SECONDS
    misses = 0
    while True:
        try:
            healthy = await asyncio.wait_for(probe(role, port), PROBE_SECONDS)
        except (OSError, asyncio.TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            healthy = False
        if healthy:
            deadline = None
            misses = 0
        elif deadline is not None:
            if time.monotonic() >= deadline:
                return "startup timed out"
        else:
            misses += 1
            if misses >= MAX_MISSES:
                return "failed consecutive local HTTP probes"
        await asyncio.sleep(PROBE_INTERVAL)


async def monitor(children, ports, stopping):
    # Probes run independently. A slow listener cannot delay detecting a
    # sibling's exit or handling a shutdown signal.
    checks = {role: asyncio.create_task(watchdog(role, ports[role])) for role in children}
    try:
        while not stopping():
            for role, proc in children.items():
                code = proc.poll()
                if code is not None:
                    print(f"{role} exited with status {code}. Stopping inference.", file=sys.stderr)
                    return 1
                if checks[role].done():
                    print(f"{role} {checks[role].result()}. Stopping inference.", file=sys.stderr)
                    return 1
            await asyncio.sleep(0.1)
        return stopping()
    finally:
        for check in checks.values():
            check.cancel()
        await asyncio.gather(*checks.values(), return_exceptions=True)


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
    vision = private_vision(variant)
    hosted = hosted_planner(token)
    profile = profile_args(variant, hosted, vision)
    if vision:
        if not profile:
            raise ConfigurationError("Private vision requires verified bundled weights.")
        models = Path(model).parent
        visual = models / VISION_GGUF
        projector = models / VISION_PROJECTOR
        if models.is_symlink() or any(p.is_symlink() or not p.is_file() or not p.stat().st_size
                                      for p in (visual, projector)):
            raise ConfigurationError("Missing verified vision weights or projector.")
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
    port = gateway_env["RT_GATEWAY_PORT"]
    if not re.fullmatch(r"[0-9]{1,5}", port) or not 1 <= int(port) <= 65535:
        raise ConfigurationError("RT_GATEWAY_PORT must be a fixed port between 1 and 65535.")
    if int(port) == 8088 or (not hosted and int(port) == 8087) or (vision and int(port) == 8089):
        raise ConfigurationError("RT_GATEWAY_PORT conflicts with a local model port.")
    ports = {"gateway": int(port)}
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
            # The largest model starts first, overlapping the two smaller
            # loads and CUDA speech initialization. Keep all roles independent.
            roles = [("worker", 8088, 2, 2, 8192, alias, model, [])]
            if not hosted:
                roles.insert(0, ("chat", 8087, 4, 3, 16384, alias, model, []))
            if vision:
                roles.insert(0, ("vision", 8089, 2, 1, 8192, "qwen-vision", str(visual),
                                 ["--mmproj", str(projector), "--no-cache-prompt", "--cache-ram", "0"]))
            for role, port, threads, slots, context, name, weights, extra in roles:
                if stopping:
                    return stopping
                ports[role] = port
                key = secrets.token_hex(32)
                keyfile = Path(state) / (role + ".key")
                keyfile.write_text(key + "\n", encoding="ascii")
                prefix = "RT_" + role.upper()
                gateway_env[prefix + "_API_KEY"] = key
                gateway_env[prefix + "_BASE_URL"] = f"http://127.0.0.1:{port}/v1"
                gateway_env[prefix + "_MODEL"] = name
                # Discourage runaway repetition in two-pass background drafts.
                # Keep the foreground tool planner on its tested defaults.
                sampling = (["--temp", "0.35", "--repeat-penalty", "1.08", "--repeat-last-n", "128"]
                            if role == "worker" else [])
                # No --media-path. Only the gateway can supply an inline
                # image to the vision role, never a path on the server.
                launch(role, [
                    llama, "--host", "127.0.0.1", "--port", str(port),
                    "--api-key-file", str(keyfile), "--model", weights, "--alias", name,
                    "--device", "CUDA0", "--n-gpu-layers", "999", "--threads", str(threads),
                    "--threads-batch", str(threads), "--parallel", str(slots), "--ctx-size", str(context),
                    "--jinja", "--reasoning", "off", "--no-ui", "--no-slots",
                    "--load-mode", "none", "--log-verbosity", "2", *sampling, *extra,
                ], {})
            if not stopping:
                launch("gateway", [gateway, *profile], gateway_env)
            return asyncio.run(monitor(children, ports, lambda: stopping))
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
