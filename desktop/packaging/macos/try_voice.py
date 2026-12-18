"""User-initiated, foreground voice preview. A fresh GPU has a hard lifetime."""
import fcntl
import hashlib
import os
from pathlib import Path
import re
import signal
import sys
import time
import uuid

import connect
import provision

DIST = Path(__file__).resolve().parents[2] / "dist"
BUNDLE = DIST / "realtime-inference-linux-sm90.tar.gz"
# This development launcher uses the tested non-instrumented release archive.
EXPECTED = "9ea3f20bf673358db3fad61537c1b418620d6a812112d3f2fd096a9c08739724"
LIFETIME = 45

# The actual server is detached by provision.py. Only the readiness check
# waits here, inside Prime. No credential leaves the sandbox in this command.
READY = r"""
set -eu
pid=$(cat /root/rt-start.pid)
[[ "$pid" =~ ^[0-9]+$ ]] || exit 1
while kill -0 "$pid" 2>/dev/null; do
    if (exec 3<>/dev/tcp/127.0.0.1/9041) 2>/dev/null; then
        echo RT_READY_TO_AUTH
        exit 0
    fi
    sleep 1
done
exit 1
"""


def create(client):
    from prime_sandboxes import CreateSandboxRequest
    request = CreateSandboxRequest(
        name="rt-voice-" + uuid.uuid4().hex[:10],
        docker_image="nvidia/cuda:12.8.1-devel-ubuntu22.04", arch="amd64",
        cpu_cores=4, memory_gb=12, disk_size_gb=38,
        gpu_count=1, gpu_type="H200_141GB", labels=["realtimechat"],
        timeout_minutes=LIFETIME)
    return client.create(request).id


def verified_archive():
    if BUNDLE.is_symlink() or not BUNDLE.is_file():
        return False
    digest = hashlib.sha256()
    with BUNDLE.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == EXPECTED


def ready(sandbox):
    data = provision.prime(["run", "--timeout", "265", sandbox, "--", "timeout", "255",
                            "bash", "-c", READY], "Voice service failed to start.", timeout=280)
    if not re.search(rb"(?m)^RT_READY_TO_AUTH\r?$", data):
        raise provision.Failure("The voice service is still unavailable.")


def run(client, existing=None, check_only=False):
    owned = None
    try:
        if existing:
            if not re.fullmatch(r"[a-z0-9]{24}", existing):
                raise provision.Failure("Invalid preview server.")
            sandbox = existing
            print("Connecting to the temporary Prime preview…", flush=True)
        else:
            if not verified_archive():
                raise provision.Failure("Missing or changed GPU archive. No sandbox requested.")
            print("Starting one billed Prime H200 for up to 45 minutes…", flush=True)
            owned = sandbox = create(client)
            print("Waiting for Prime to assign the GPU…", flush=True)
            client.wait_for_creation(sandbox, max_attempts=90)
            print("Preparing the speech and chat models on Prime…", flush=True)
            if provision.main([sandbox, "--archive", str(BUNDLE), "--sha256", EXPECTED]):
                return 1
        ready(sandbox)
        if not check_only:
            print("Keep this window open. Choose Start mic in Realtime Desktop. "
                  "Quit the app to disconnect.", flush=True)
        args = [sandbox] + (["--check-only"] if check_only else [])
        if owned:
            # The original pinned archive predates the optional health
            # profile. Its clean bootstrap verifies these exact weights.
            # A borrowed server can advertise the same alias for any model.
            print("Whisper small.en · Qwen3-1.7B Q8_0 · Piper LJSpeech medium", flush=True)
            return connect.main(args, provisioned_profile="prime-small-en-v1")
        return connect.main(args)
    finally:
        if owned:
            try:
                client.delete(owned)
                print("Temporary Prime server released.", flush=True)
            except Exception:
                print("Could not confirm shutdown. Check Prime sandbox " + owned +
                      ". The 45-minute limit still applies.", file=sys.stderr)


def warm_server():
    # An optional local hint left by the developer. Never delete a borrowed GPU.
    hint = DIST / ".voice-preview"
    if not hint.is_file() or hint.is_symlink():
        return None
    fields = hint.read_text().split()
    if len(fields) == 2 and fields[1].isdigit() and time.time() < int(fields[1]):
        return fields[0]
    return None


def main():
    def interrupt(*_):
        raise KeyboardInterrupt

    if sys.platform != "darwin" or not connect.APP.is_file():
        print("Keep this shortcut beside the desktop source and its built Mac app.")
        return 1
    if sys.argv[1:] not in ([], ["--check-only"]):
        return 2
    signal.signal(signal.SIGHUP, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    try:
        from prime_sandboxes import APIClient, SandboxClient
        with (DIST / ".voice-lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("A voice preview is already running. Check the other Terminal window.")
                return 1
            return run(SandboxClient(APIClient()), warm_server(), "--check-only" in sys.argv)
    except KeyboardInterrupt:
        return 130
    except provision.Failure as error:
        print(error, file=sys.stderr)
    except Exception:
        print("Could not start Prime voice. Check the Prime CLI sign-in and GPU availability.",
              file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
