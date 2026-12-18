"""Linux-only lifecycle checks. No model, network, CUDA, or voice dependencies."""
import argparse
import os
from pathlib import Path
import secrets
import signal
import subprocess
import tempfile
import time

ENTRY = Path(__file__).resolve().parents[1] / "packaging/prime/serve.sh"

FAKE = r'''#!/usr/bin/python3 -I
import os
from pathlib import Path
import signal
import sys
import time

root = Path(__file__).parent
if root.name == "bin":
    root = root.parent
env = os.environ
home = Path(env["HOME"])
role = home.name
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
    assert role in ("chat", "worker")
    assert not any(name.startswith("RT_") for name in env)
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
time.sleep(30)
'''


def exercise(root, event, *, variant=None, override=None):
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
    invalid = event in ("symlink", "ambiguous", "same-key", "missing-model",
                        "invalid-team", "insecure", "link", "override", "missing-key")
    if isinstance(event, str) and event not in ("symlink", "crash"):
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
        lock = 'exec 9<"$HOME/rt"; flock -n 9; '
        if override == "alias":
            env["RT_CHAT_MODEL"] = "custom"
        elif override == "weights":
            env["RT_GGUF_MODEL"] = str(root / "chat.gguf")
        elif override == "unverified":
            lock = ""
        else:
            prefix = "prime-hosted" if event == "hosted" else "prime"
            (root / "expected-profile").write_text(f"{prefix}-{variant.split('.')[0]}-en-v1")
        command = ["/bin/bash", "-ec", lock + 'exec "$@"', "fixture",
                   "/usr/bin/python3", "-I", "-B", ENTRY.with_name("supervisor.py"),
                   "--verified-weights", variant]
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
            else:
                service.send_signal(signal.SIGTERM if event == "hosted" else event)
        out, err = service.communicate(timeout=8)
        assert token.encode() not in out + err and b"private diagnostic" not in out + err
        assert provider_key.encode() not in out + err
        if invalid:
            assert service.returncode and not list(root.glob("*.pid"))
        elif event == "crash":
            assert service.returncode == 1 and b"gateway exited with status -9" in err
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
    for scenario in ("symlink", signal.SIGHUP, signal.SIGTERM, signal.SIGINT, "crash",
                     "hosted", "ambiguous", "same-key", "missing-model", "invalid-team",
                     "insecure", "link", "override", "missing-key"):
        with tempfile.TemporaryDirectory(prefix="supervisor test ") as work:
            exercise(Path(work), scenario)
    for variant in ("small.en", "base.en"):
        for scenario in (signal.SIGTERM, "hosted"):
            with tempfile.TemporaryDirectory(prefix="verified launch ") as work:
                exercise(Path(work), scenario, variant=variant)
    for override in ("alias", "weights", "unverified"):
        with tempfile.TemporaryDirectory(prefix="custom launch ") as work:
            exercise(Path(work), signal.SIGTERM, variant="small.en", override=override)
    print("Bundled and custom gateway profile checks passed.")
    print("Supervisor credential isolation, redaction, group shutdown and cleanup passed.")
