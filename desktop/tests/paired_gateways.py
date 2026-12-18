"""Run pace_context against two copies of the same CUDA gateway on one Linux GPU.

Only for a disposable, provisioned benchmark host. Uses private credentials,
fixed synthetic fixtures, a loopback-only relay and a disabled upstream.
Keep the shipped gateway (9041) separate. The two test listeners are reaped
on exit. The output directory must be new, on a trusted local filesystem.
"""
import argparse
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PORTS = {"base": 9042, "wide": 9043}


def environment(runtime, token, arm, out):
    cuda = runtime / "voice/lib/python3.10/site-packages/nvidia"
    libs = [str(cuda / name / "lib") for name in ("cudnn", "cublas", "cuda_nvrtc")]
    libs.extend(["/usr/local/cuda/lib64", "/usr/local/nvidia/lib64", "/usr/local/nvidia/lib"])
    env = {
        "PATH": "/usr/bin:/bin", "HOME": str(out), "LANG": "C.UTF-8",
        "CUDA_VISIBLE_DEVICES": "0", "RT_REQUIRE_CUDA": "1",
        "LD_LIBRARY_PATH": ":".join(libs),
        "RT_GATEWAY_TOKEN": token, "RT_GATEWAY_PORT": str(PORTS[arm]),
        "RT_CHAT_BASE_URL": "http://127.0.0.1:1/v1", "RT_CHAT_MODEL": "qwen",
        "RT_WHISPER_MODEL": str(runtime / "models/ggml-small.en.bin"),
        "RT_PIPER_PYTHON": str(runtime / "voice/bin/python"),
        "RT_PIPER_MODEL": str(runtime / "models/en_US-ljspeech-medium.onnx"),
        "RT_ASR_TIMING_FILE": str(out / (arm + ".jsonl")),
    }
    if arm == "wide":
        env["RT_ASR_PARTIAL_CONTEXT"] = "wide"
    return env


@contextmanager
def child(command, env, output=None):
    with subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL,
                          stdout=output, stderr=subprocess.DEVNULL if output is not None else None,
                          start_new_session=True) as proc:
        try:
            yield proc
        finally:
            # A failed harness may leave a descendant in this session.
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                if sig == signal.SIGTERM:
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass


def wait_for_port(proc, arm):
    deadline = time.monotonic() + 45
    while proc.poll() is None and time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", PORTS[arm]), timeout=0.25):
                return
        except OSError:
            time.sleep(0.1)
    raise SystemExit(arm + " gateway failed to start")


def interrupted(signum, _frame):
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", default=Path("/root/rt"), type=Path)
    parser.add_argument("--clip", required=True, type=Path)
    parser.add_argument("--clips", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iterations", default=2, type=int, choices=range(1, 7))
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    os.umask(0o077)
    out = args.output.resolve()
    out.mkdir(mode=0o700)
    token = secrets.token_hex(32)
    binaries = ROOT / "target/release"
    command = [sys.executable, "-B", str(HERE / "pace_context.py"),
               "--binary", str(binaries / "realtime-desktop"), "--clip", str(args.clip),
               "--clips", str(args.clips), "--iterations", str(args.iterations)]
    with ExitStack() as stack:
        for arm, port in PORTS.items():
            env = environment(args.runtime.resolve(), token, arm, out)
            server = stack.enter_context(child([binaries / "rt-gateway"], env, subprocess.DEVNULL))
            wait_for_port(server, arm)
            command.extend(["--" + arm + "-port", str(port), "--" + arm + "-pid", str(server.pid)])
        test = stack.enter_context(child(command, {
            "PATH": "/usr/bin:/bin", "HOME": str(out), "LANG": "C.UTF-8",
            "RT_GATEWAY_TOKEN": token,
        }))
        return test.wait(timeout=90 + 90 * args.iterations)


if __name__ == "__main__":
    raise SystemExit(main())
