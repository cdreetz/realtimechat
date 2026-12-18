"""Linux-only lifecycle checks with disposable loopback listeners and no models."""
import argparse
import os
from pathlib import Path
import secrets
import shutil
import signal
import subprocess
import tempfile
import time

ENTRY = Path(__file__).resolve().parents[1] / "packaging/prime/serve.sh"


def model_downloads(root):
    # Hermetic PATH. Only this fake curl can run. Its deliberately corrupt
    # output must fail the real SHA check without publishing any weights.
    for name in ("mkdir", "mktemp", "sha256sum", "ln", "rm", "rmdir"):
        (root / name).symlink_to(shutil.which(name))
    curl = root / "curl"
    curl.write_text(r'''#!/usr/bin/python3 -I
from pathlib import Path
import sys
with (Path(__file__).parent / "args").open("a") as log:
    for i, arg in enumerate(sys.argv[1:], 1):
        print(arg, file=log)
        if arg == "--output":
            Path(sys.argv[i+1]).write_bytes(b"corrupt")
''')
    curl.chmod(0o700)
    args = root / "args"
    models = root / "models"

    def fetch(**extra):
        args.unlink(missing_ok=True)
        result = subprocess.run(["/bin/bash", ENTRY.with_name("models.sh"), models],
                                env=dict(PATH=str(root), **extra), capture_output=True, timeout=5)
        assert result.returncode and not result.stdout and not any(models.iterdir())
        if not args.exists():
            return []
        assert b"SHA-256 mismatch" in result.stderr
        return args.read_text().splitlines()

    ordinary = fetch()
    enabled = fetch(RT_PRIVATE_VISION="1")
    assert ordinary.count("--url") == 4 and not any("Qwen3VL" in arg for arg in ordinary)
    assert enabled.count("--url") == 6 and "--parallel" in enabled
    assert enabled[enabled.index("--parallel-max")+1] == "3"
    commit = "1cd86afb9a95c410a6038ab3b40d8b578c892266"
    base = f"https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct-GGUF/resolve/{commit}"
    for file in ("Qwen3VL-4B-Instruct-Q4_K_M.gguf", "mmproj-Qwen3VL-4B-Instruct-F16.gguf"):
        assert f"{base}/{file}?download=true" in enabled
    assert not fetch(RT_PRIVATE_VISION="yes")
    assert not fetch(RT_PRIVATE_VISION="1", RT_PRIME_CHAT_MODEL="hosted")
    (models / "mmproj-Qwen3VL-4B-Instruct-F16.gguf").symlink_to(root / "missing")
    result = subprocess.run(["/bin/bash", ENTRY.with_name("models.sh"), models],
                            env=dict(PATH=str(root), RT_PRIVATE_VISION="1"), capture_output=True, timeout=5)
    assert result.returncode and b"Refusing to replace" in result.stderr and not args.exists()


FAKE = r'''#!/usr/bin/python3 -I
import os
from pathlib import Path
import signal
import socket
import sys
import time

root = Path(__file__).parent
if root.name == "bin":
    root = root.parent
env = os.environ
home = Path(env["HOME"])
role = home.name
vision = (root / "vision").is_file()
assert os.getpid() == os.getpgrp() == os.getsid(0)
assert "UNRELATED_KEY" not in env
assert "RT_GATEWAY_TOKEN_FILE" not in env
assert env["CUDA_VISIBLE_DEVICES"] == "3"
assert (home.stat().st_mode & 0o777) == 0o700
cache = home / ".nv/ComputeCache"
cache.mkdir(parents=True)
(cache / "artifact").write_text("cache")
(home / "outside").symlink_to(root / "sentinel")
if role == "gateway":
    profile = root / "expected-profile"
    expected = ["--managed-profile", profile.read_text()] if profile.exists() else []
    assert sys.argv[1:] == expected
    assert "RT_MANAGED_PROFILE" not in env
    assert env["RT_REQUIRE_CUDA"] == "1"
    assert env["RT_GATEWAY_STATE_DIR"] == str(root / "persistent")
    credential = env["RT_GATEWAY_TOKEN"]
    assert credential == (root / "token").read_text().strip()
    hosted = (root / "provider").exists()
    for name in (("worker",) if hosted else ("chat", "worker")):
        assert env["RT_" + name.upper() + "_API_KEY"] == (home.parent / (name + ".key")).read_text().strip()
    assert env["RT_CHAT_API_KEY"] != env["RT_WORKER_API_KEY"]
    assert "RT_PRIVATE_VISION" not in env
    fields = {key for key in env if key.startswith("RT_VISION_")}
    if vision:
        assert not hosted
        assert fields == {"RT_VISION_BASE_URL", "RT_VISION_MODEL", "RT_VISION_API_KEY"}
        assert env["RT_VISION_BASE_URL"] == "http://127.0.0.1:8089/v1"
        assert env["RT_VISION_MODEL"] == "qwen-vision"
        assert env["RT_VISION_API_KEY"] == (home.parent / "vision.key").read_text().strip()
        assert len({env[f"RT_{role}_API_KEY"] for role in ("VISION", "CHAT", "WORKER")} | {credential}) == 4
        for name, port in (("CHAT", 8087), ("WORKER", 8088)):
            assert env[f"RT_{name}_BASE_URL"] == f"http://127.0.0.1:{port}/v1"
            assert env[f"RT_{name}_MODEL"] == "qwen"
    else:
        assert not fields and not (home.parent / "vision.key").exists()
    if hosted:
        assert env["RT_CHAT_BASE_URL"] == "https://api.pinference.ai/api/v1"
        assert env["RT_CHAT_MODEL"] == "example/foreground"
        assert env["RT_CHAT_API_KEY"] == (root / "provider").read_text().strip()
        assert env["RT_PRIME_TEAM_ID"] == "test_team-1"
        assert "RT_PRIME_API_KEY_FILE" not in env
        assert env["RT_WORKER_BASE_URL"] == "http://127.0.0.1:8088/v1"
        assert env["RT_WORKER_MODEL"] == "qwen"
        assert not (home.parent / "chat.key").exists()
        print("private diagnostic", env["RT_CHAT_API_KEY"], flush=True)
    else:
        assert "RT_PRIME_TEAM_ID" not in env
else:
    assert role in ("chat", "worker", "vision")
    assert not any(name.startswith("RT_") for name in env)
    assert "--no-ui" in sys.argv and "--media-path" not in sys.argv
    if role == "vision":
        assert vision
        for flag, value in (("--host", "127.0.0.1"), ("--port", "8089"),
                            ("--alias", "qwen-vision"), ("--cache-ram", "0"),
                            ("--model", str(root / "rt/models/Qwen3VL-4B-Instruct-Q4_K_M.gguf")),
                            ("--mmproj", str(root / "rt/models/mmproj-Qwen3VL-4B-Instruct-F16.gguf"))):
            assert sys.argv.count(flag) == 1 and sys.argv[sys.argv.index(flag)+1] == value
        assert "--no-cache-prompt" in sys.argv
        assert int(sys.argv[sys.argv.index("--ctx-size")+1]) >= 8192
    else:
        assert not {"--no-cache-prompt", "--cache-ram", "--mmproj"}.intersection(sys.argv)
    for flag, expected in (("--temp", "0.35"), ("--repeat-penalty", "1.08"), ("--repeat-last-n", "128")):
        if role == "worker":
            assert sys.argv[sys.argv.index(flag)+1] == expected
        else:
            assert flag not in sys.argv
    keyfile = Path(sys.argv[sys.argv.index("--api-key-file") + 1])
    assert (keyfile.stat().st_mode & 0o777) == 0o600
    credential = keyfile.read_text().strip()
    assert len(credential) == 64
assert credential not in " ".join(sys.argv)
print("private diagnostic", credential, flush=True)
print("private diagnostic", credential, file=sys.stderr, flush=True)
if (root / "stubborn").exists():
    if role == "chat":
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if role == "gateway" and os.fork() == 0:
        role = "piper"
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
(root / (role + ".pid")).write_text(str(os.getpid()))
mode = root / "watchdog"
if mode.exists():
    scenario = mode.read_text()
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    port = server.getsockname()[1]
    marker = root / (role + ".port")
    tmp = marker.with_suffix(".part")
    tmp.write_text(str(port))
    tmp.rename(marker)
    history = ""
    while True:
        conn, _ = server.accept()
        with conn:
            conn.settimeout(5)
            data = b""
            while not data.endswith(b"\r\n\r\n"):
                chunk = conn.recv(1024)
                assert chunk and len(data) < 2048
                data += chunk
            path = "/v1/health" if role == "gateway" else "/health"
            # Exact request shape excludes credentials and user input.
            assert data == (f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                            "Connection: close\r\n\r\n").encode("ascii")
            status = "401 Unauthorized" if role == "gateway" else "200 OK"
            event = "+"
            if role == "gateway" and scenario in ("cold-hang", "stop-hung"):
                event = "!"
            if (role, scenario) in (("worker", "hot-hang"), ("vision", "vision-hang")):
                # First two failures recover. Only the consecutive stalls
                # after the second success should take down the stack.
                if len(history) in (1, 2):
                    status, event = "503 Not Ready", "-"
                elif len(history) >= 4:
                    event = "!"
            history += event
            (root / (role + ".seen")).write_text(history)
            if event == "!":
                conn.sendall(b"HTTP/1.1 200 OK\r\nX-Private: " + credential.encode())
                try:
                    assert conn.recv(1) == b""
                except ConnectionResetError:
                    pass
            else:
                conn.sendall(f"HTTP/1.1 {status}\r\nContent-Length: 0\r\n\r\n".encode())
time.sleep(30)
'''


# Only this isolated test harness shortens timers and redirects local ports.
# The packaged entrypoints accept neither overrides nor external probe URLs.
WATCHDOG = r'''
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
import supervisor
supervisor.STARTUP_SECONDS = 2
supervisor.PROBE_INTERVAL = 0.12
supervisor.PROBE_SECONDS = 30 if Path("watchdog").read_text() == "stop-hung" else 0.2
original = supervisor.probe
async def fixture(role, port):
    assert port == {"chat": 8087, "worker": 8088, "vision": 8089, "gateway": 9041}[role]
    return await original(role, int(Path(role + ".port").read_text()))
supervisor.probe = fixture
sys.exit(supervisor.run(sys.argv[2] if len(sys.argv) > 2 else None))
'''


def exercise(root, event, *, variant=None, override=None, vision=False):
    token = secrets.token_hex(32)
    provider_key = secrets.token_hex(32)
    for name in ("llama", "gateway", "python"):
        exe = root / name
        exe.write_text(FAKE)
        exe.chmod(0o700)
    for name in ("chat.gguf", "speech.bin", "voice.onnx", "voice.onnx.json", "sentinel"):
        (root / name).write_text("fixture")
    keyfile = root / "token"
    keyfile.write_text(token + "\n")
    keyfile.chmod(0o600)
    state = root / "tmp"
    state.mkdir()
    env = dict(PATH="/usr/bin:/bin", TMPDIR=str(state), CUDA_VISIBLE_DEVICES="3",
               RT_GATEWAY_TOKEN_FILE=str(keyfile), RT_GATEWAY_STATE_DIR=str(root / "persistent"), RT_GATEWAY_BIN=str(root / "gateway"),
               RT_LLAMA_SERVER=str(root / "llama"), RT_GGUF_MODEL=str(root / "chat.gguf"),
               RT_WHISPER_MODEL=str(root / "speech.bin"), RT_PIPER_PYTHON=str(root / "python"),
               RT_PIPER_MODEL=str(root / "voice.onnx"), UNRELATED_KEY=token,
               RT_MANAGED_PROFILE="prime-small-en-v1")
    roles = ["chat", "worker", "gateway"]
    watch = event in ("cold-hang", "hot-hang", "stop-hung", "vision-hang")
    invalid = event in ("symlink", "ambiguous", "same-key", "missing-model", "port-zero",
                        "invalid-team", "insecure", "link", "override", "missing-key")
    if event == "port-zero":
        env["RT_GATEWAY_PORT"] = "0"
    if vision:
        env["RT_PRIVATE_VISION"] = "1"
        (root / "vision").touch()
        roles.append("vision")
        invalid |= not variant or event == "hosted" or override is not None
    if override == "vision-override":
        env["RT_VISION_BASE_URL"] = "https://example.invalid/v1"
        invalid = True
    if override == "vision-invalid":
        env["RT_PRIVATE_VISION"] = "true"
        invalid = True
    if override == "vision-port":
        env["RT_GATEWAY_PORT"] = "8089"
    if isinstance(event, str) and not watch and event not in ("symlink", "crash", "port-zero"):
        roles.remove("chat")
        provider = root / "provider"
        provider.write_text((token if event == "same-key" else provider_key) + "\n")
        provider.chmod(0o644 if event == "insecure" else 0o600)
        env.update(RT_PRIME_CHAT_MODEL="example/foreground", RT_PRIME_TEAM_ID="test_team-1",
                   RT_PRIME_API_KEY_FILE=str(provider))
        if event == "link":
            provider.rename(root / "actual")
            provider.symlink_to(root / "actual")
        elif event == "ambiguous":
            env["RT_CHAT_MODEL"] = "private"
        elif event == "override":
            env["RT_CHAT_BASE_URL"] = "https://example.invalid/v1"
        elif event == "invalid-team":
            env["RT_PRIME_TEAM_ID"] = "invalid team"
        elif event == "missing-model":
            del env["RT_PRIME_CHAT_MODEL"]
        elif event == "missing-key":
            del env["RT_PRIME_API_KEY_FILE"]
    if event == "crash":
        (root / "stubborn").touch()
        roles.append("piper")
    if event == "symlink":
        keyfile.rename(root / "original")
        keyfile.symlink_to(root / "original")
    command = ["/bin/bash", "-x", ENTRY]
    if watch:
        (root / "watchdog").write_text(event)
        command = ["/usr/bin/python3", "-I", "-B", "-c", WATCHDOG, str(ENTRY.parent)]
    if variant:
        # Reproduce bootstrap's paths and inherited directory descriptor
        # without downloading weights or requiring a CUDA host.
        env["HOME"] = str(root)
        for name, source, target in (
            ("RT_GATEWAY_BIN", "gateway", "bin/rt-gateway"),
            ("RT_LLAMA_SERVER", "llama", "bin/llama-server"),
            ("RT_PIPER_PYTHON", "python", "rt/voice/bin/python"),
            ("RT_PIPER_MODEL", "voice.onnx", "rt/models/en_US-ljspeech-medium.onnx"),
            ("RT_GGUF_MODEL", "chat.gguf", "rt/models/Qwen3-1.7B-Q8_0.gguf"),
            ("RT_WHISPER_MODEL", "speech.bin", f"rt/models/ggml-{variant}.bin"),
        ):
            path = root / target
            path.parent.mkdir(parents=True, exist_ok=True)
            os.link(root / source, path)
            env[name] = str(path)
        os.link(root / "voice.onnx.json", env["RT_PIPER_MODEL"] + ".json")
        if vision:
            (root / "rt/models/Qwen3VL-4B-Instruct-Q4_K_M.gguf").write_text("model")
            projector = root / "rt/models/mmproj-Qwen3VL-4B-Instruct-F16.gguf"
            if override == "vision-link":
                projector.symlink_to(root / "sentinel")
            elif override != "vision-missing":
                projector.write_text("projector")
        lock = 'exec 9<"$HOME/rt"; flock -n 9; '
        if override == "alias":
            env["RT_CHAT_MODEL"] = "custom"
        elif override == "weights":
            env["RT_GGUF_MODEL"] = str(root / "chat.gguf")
        elif override == "unverified":
            lock = ""
        else:
            prefix = "prime-vision" if vision else "prime-hosted" if event == "hosted" else "prime"
            (root / "expected-profile").write_text(f"{prefix}-{variant.split('.')[0]}-en-v1")
        if watch:
            command.append(variant)
        else:
            command = ["/usr/bin/python3", "-I", "-B", ENTRY.with_name("supervisor.py"),
                       "--verified-weights", variant]
        command = ["/bin/bash", "-ec", lock + 'exec "$@"', "fixture", *command]
    # Simulate nohup. The exec'd supervisor needs to re-enable SIGHUP.
    previous = signal.signal(signal.SIGHUP, signal.SIG_IGN)
    try:
        service = subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, cwd=root, env=env, start_new_session=True,
        )
    finally:
        signal.signal(signal.SIGHUP, previous)
    pids = {}
    try:
        if not invalid:
            deadline = time.monotonic() + 6
            while len(pids) < len(roles):
                assert service.poll() is None, "supervisor terminated before all roles started"
                assert time.monotonic() < deadline, "startup timeout"
                for role in roles:
                    marker = root / (role + ".pid")
                    if marker.is_file() and marker.stat().st_size:
                        pids[role] = int(marker.read_text())
                time.sleep(0.025)
            if event == "crash":
                os.kill(pids["gateway"], signal.SIGKILL)
            elif event == "stop-hung":
                while not (root / "gateway.seen").exists():
                    assert service.poll() is None and time.monotonic() < deadline
                    time.sleep(0.025)
                service.send_signal(signal.SIGTERM)
            elif not watch:
                service.send_signal(signal.SIGTERM if event == "hosted" else event)
        out, err = service.communicate(timeout=8)
        assert token.encode() not in out + err and b"private diagnostic" not in out + err
        assert provider_key.encode() not in out + err
        if invalid:
            assert service.returncode and not list(root.glob("*.pid"))
        elif event == "crash":
            assert service.returncode == 1 and b"gateway exited with status -9" in err
        elif event == "cold-hang":
            assert service.returncode == 1 and b"gateway startup timed out" in err
            assert (root / "gateway.seen").read_text().startswith("!")
        elif event in ("hot-hang", "vision-hang"):
            stalled = "vision" if event == "vision-hang" else "worker"
            assert service.returncode == 1 and stalled.encode() + b" failed consecutive local HTTP probes" in err
            assert (root / (stalled + ".seen")).read_text() == "+--+!!!"
        elif event == "stop-hung":
            assert service.returncode == 128 + signal.SIGTERM
        else:
            assert service.returncode == 128 + (signal.SIGTERM if event == "hosted" else event)
            if event == "hosted":
                assert not (root / "chat.pid").exists()
        assert not any(Path(f"/proc/{pid}").exists() for pid in pids.values()), "surviving worker"
        assert not any(state.iterdir()), "private state or cache left behind"
        assert (root / "sentinel").read_text() == "fixture"
    finally:
        if service.poll() is None:
            service.kill()
            service.wait(timeout=3)
        for role, pid in pids.items():
            if Path(f"/proc/{pid}").exists():
                try:
                    if role == "piper":
                        os.kill(pid, signal.SIGKILL)
                    else:
                        os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu-gateway", type=Path, help="Additionally verify CPU build refusal")
    args = parser.parse_args()
    if args.cpu_gateway:
        result = subprocess.run([args.cpu_gateway.resolve(strict=True)], env={"RT_REQUIRE_CUDA": "1"},
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=5)
        assert result.returncode and b"RT_REQUIRE_CUDA requires a CUDA gateway build" in result.stderr
        print("CPU gateway rejected before model loading.")
    with tempfile.TemporaryDirectory(prefix="vision weights ") as work:
        model_downloads(Path(work))
    for scenario in ("symlink", signal.SIGHUP, signal.SIGTERM, signal.SIGINT, "crash",
                     "port-zero", "cold-hang", "hot-hang", "stop-hung",
                     "hosted", "ambiguous", "same-key", "missing-model", "invalid-team",
                     "insecure", "link", "override", "missing-key"):
        with tempfile.TemporaryDirectory(prefix="supervisor test ") as work:
            exercise(Path(work), scenario)
    for variant in ("small.en", "base.en"):
        for scenario in (signal.SIGTERM, "hosted"):
            with tempfile.TemporaryDirectory(prefix="verified launch ") as work:
                exercise(Path(work), scenario, variant=variant)
            with tempfile.TemporaryDirectory(prefix="verified vision ") as work:
                exercise(Path(work), scenario, variant=variant, vision=True)
    with tempfile.TemporaryDirectory(prefix="vision watchdog ") as work:
        exercise(Path(work), "vision-hang", variant="small.en", vision=True)
    with tempfile.TemporaryDirectory(prefix="vision direct ") as work:
        exercise(Path(work), signal.SIGTERM, vision=True)
    for override in ("alias", "weights", "unverified", "vision-override", "vision-invalid",
                     "vision-port", "vision-missing", "vision-link"):
        with tempfile.TemporaryDirectory(prefix="vision refusal ") as work:
            exercise(Path(work), signal.SIGTERM, variant="small.en", vision=True, override=override)
    print("Verified private vision routes, isolation, cache settings and watchdog passed.")
    for override in ("alias", "weights", "unverified"):
        with tempfile.TemporaryDirectory(prefix="custom launch ") as work:
            exercise(Path(work), signal.SIGTERM, variant="small.en", override=override)
    print("Bundled and custom gateway profile checks passed.")
    print("Supervisor credential isolation, redaction, group shutdown and cleanup passed.")
