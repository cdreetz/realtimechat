"""Opt-in, billable Prime Inference test with synthetic speech on a Linux GPU.

From desktop/ export RT_CHAT_BASE_URL=https://api.pinference.ai/api/v1,
RT_CHAT_API_KEY, RT_WHISPER_MODEL, RT_PIPER_PYTHON and RT_PIPER_MODEL in a
private environment. Optional RT_PRIME_TEAM_ID needs a team-aware gateway.
Use the CUDA rt-gateway binary directly. The packaged supervisor starts its
own local planner. Run sequentially in a detached shell.

    umask 077
    RT_CHAT_MODEL=openai/gpt-oss-20b python3 tests/hosted_voice.py --hosted > a.jsonl
    RT_CHAT_MODEL=qwen/qwen3-30b-a3b-instruct-2507 python3 tests/hosted_voice.py --hosted > b.jsonl
    python3 tests/compare_corrections.py a.jsonl b.jsonl

Keep both files even on failure. Do not chain the runs with && or set -e.
Use --voice piper on BOTH commands for the second input condition. Synthetic
transcripts, including tentative hypotheses, reach the hosted planner. No
real desktop, physical mic or playback is enabled. Use the same helper, ASR
and voice files.
"""
import argparse
import logging
import os
from pathlib import Path
import re
import secrets
import selectors
import signal
import subprocess
import tempfile
from unittest.mock import patch

import continuous_voice as cv
import corrected_voice
from compare_corrections import MODELS


def environments(home, source):
    base = "https://api.pinference.ai/api/v1"
    cv.require(source["RT_CHAT_BASE_URL"] in (base, base + "/")
               and source["RT_CHAT_MODEL"] in MODELS
               and re.fullmatch(r"[!-~]+", source["RT_CHAT_API_KEY"]), "invalid provider")
    # The long-lived provider key belongs to the gateway alone. Never pass it
    # on argv or to fixture synthesis, the launcher or the remote helper.
    common = dict(HOME=home, PATH=source.get("PATH", os.defpath),
                  RT_PIPER_PYTHON=source["RT_PIPER_PYTHON"], RT_PIPER_MODEL=source["RT_PIPER_MODEL"])
    gateway = dict(common, RT_GATEWAY_TOKEN=secrets.token_hex(32), RT_GATEWAY_PORT="0",
                   RT_REQUIRE_CUDA="1", RT_WHISPER_MODEL=source["RT_WHISPER_MODEL"],
                   RT_CHAT_BASE_URL=base, RT_CHAT_API_KEY=source["RT_CHAT_API_KEY"],
                   RT_CHAT_MODEL=source["RT_CHAT_MODEL"])
    for key in ("LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES"):
        if key in source:
            gateway[key] = source[key]
    if "RT_PRIME_TEAM_ID" in source:
        cv.require(re.fullmatch(r"[A-Za-z0-9_-]{1,128}", source["RT_PRIME_TEAM_ID"]),
                   "invalid team setting")
        gateway["RT_PRIME_TEAM_ID"] = source["RT_PRIME_TEAM_ID"]
    client = dict(common, RT_REMOTE_MODEL=gateway["RT_CHAT_MODEL"],
                  RT_REMOTE_API_KEY=gateway["RT_GATEWAY_TOKEN"])
    return gateway, client


def run(args):
    output = cv.report
    with tempfile.TemporaryDirectory() as home:
        gateway, client = environments(home, os.environ)

        def report(**row):
            if "profile" in row:
                row["planner"] = client["RT_REMOTE_MODEL"]
            output(**row)

        with subprocess.Popen([str(args.gateway.resolve(strict=True))], start_new_session=True,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, env=gateway) as proc:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(proc.stdout, selectors.EVENT_READ)
                    cv.require(ready.select(60), "gateway startup timed out")
                match = re.fullmatch(rb"Listening on 127\.0\.0\.1:([1-9][0-9]{0,4})\n",
                                     proc.stdout.readline(128))
                cv.require(match, "gateway startup failed")
                client["RT_REMOTE_BASE_URL"] = f"http://127.0.0.1:{match[1].decode()}/v1"
                with patch.dict(os.environ, client, clear=True), patch.object(cv, "report", report):
                    corrected_voice.run(args)
            finally:
                # The gateway and any Piper child share this private group.
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def stop(_signum, _frame):
    # Let the finally block clean up the dedicated gateway group on timeout.
    raise SystemExit(143)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hosted", action="store_true", required=True, help="allow paid synthetic requests")
    parser.add_argument("--gateway", type=Path, default=Path("target/release/rt-gateway"))
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--voice", choices=("espeak", "piper"), default="espeak")
    parser.set_defaults(remote=True, check=False, show_answers=False)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    signal.signal(signal.SIGTERM, stop)
    try:
        run(args)
    except Exception as exc:
        cv.report(status="failed", voice=args.voice, remote=True,
                  reason=str(exc) if isinstance(exc, cv.Check) else type(exc).__name__)
        raise SystemExit(1) from None
    cv.report(status="passed", voice=args.voice, remote=True)
