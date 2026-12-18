"""One synthetic new-window placement, streamed explanation and typed follow-up.

From desktop/ on the private Linux gateway, use Python 3.10+ with websockets 10–15:
    export RT_GATEWAY_TOKEN_FILE="$HOME/rt/gateway.token"
    export RT_PIPER_PYTHON="$HOME/rt/voice/bin/python"
    export RT_PIPER_MODEL="$HOME/rt/models/en_US-ljspeech-medium.onnx"
    python3 -B tests/chrome_layout_voice.py --binary target/release/realtime-desktop --tts

Linux --write-clip PATH exports just the seeded synthetic PCM and digest, offline.
Replay that fixture with --clip PATH --sha256 DIGEST. Use only the digest from
the trusted generator, never a personal recording. Mac replay also requires
--sandbox ID for a private Prime tunnel and --binary pointing to the Rust helper.

Preview only. No microphone, playback, approvals or live desktop. Milliseconds
start at the first scheduled frame except followup timings, which start at
typed submission. TTS measures onset before the typed turn interrupts it.
"""
import argparse
import asyncio
from contextlib import ExitStack
from hashlib import sha256
from http.client import HTTPConnection
import json
import logging
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from time import monotonic
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_voice as voice
from continuous_voice import Check, SILENCE, require
from forecast_voice import credentials, ms, send
from remote_action import PREVIEW, feed


PROMPT = "Open a new Chrome window on the left and explain gravity."
WORDS = PROMPT[:-1].lower().split()
FOLLOW = "Move it right."
NEW = {"kind": "chrome", "mode": {"new_window_at": "left"}}
RIGHT = {"kind": "chrome", "mode": {"follow": "right"}}
PRIVATE = {"prime-small-en-v1", "prime-base-en-v1",
           "prime-vision-small-en-v1", "prime-vision-base-en-v1"}


def recording(args):
    if not args.clip:
        with patch.object(voice, "PROMPT", PROMPT):
            return voice.fixture()
    fd = os.open(args.clip, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and 48000 <= info.st_size <= 6 * 48000 and info.st_size % 960 == 0,
                "Expected a bounded synthetic Piper clip.")
        pcm = stream.read(info.st_size + 1)
    require(len(pcm) == info.st_size and sha256(pcm).hexdigest() == args.sha256,
            "Synthetic recording digest mismatch.")
    return pcm


def masked(text):
    return re.sub(r"[^ ,.!?]+", lambda m: m[0] if m[0].lower() in WORDS else "[?]", text[:256])


def on_topic(text):
    # Conservative lexical check, not a grade of scientific completeness.
    lower = text.lower()
    return bool(re.search(r"\b(?:gravity|gravitational)\b", lower)
                and re.search(r"\b(?:attract\w*|pull\w*|draw\w*|curv\w*|warp\w*)\b", lower)
                and re.search(r"\b(?:mass\w*|objects?|matter|bod(?:y|ies)|earth|planets?|"
                              r"space(?:time)?|ground|things|everything)\b", lower)
                and not re.search(r"\b(?:chrome|browser|windows?|preview|opened|repel\w*|repulsion)\b",
                                  lower))


async def packet(ws):
    while True:
        item = await voice.event(ws)
        if isinstance(item, bytes):
            require(item and len(item) % 2 == 0, "Invalid reply PCM.")
            return item
        if item["type"] == "preview":
            require(item["actions"] == [], "Unexpected action proposal.")
        elif item["type"] != "metric" or item["label"] == "Model start":
            return item


async def expect(ws, kind, **fields):
    item = await packet(ws)
    require(isinstance(item, dict) and item["type"] == kind and fields.items() <= item.items(),
            "Unexpected event while waiting for " + kind + ".")
    return item


async def dispatch(ws, action, previous=None):
    event = await expect(ws, "action", action=action, early=False, status="running", detail="")
    ident = event["id"]
    require(type(ident) is int and 0 < ident < 2**53 and ident != previous,
            "Invalid or reused action ID.")
    return ident


async def hear(ws, pcm, row, start, *, filtered=False):
    sender = asyncio.create_task(feed(ws, pcm + SILENCE * 60, start))
    try:
        await expect(ws, "clear_audio")
        await expect(ws, "state", state="hearing")
        row["hearing_ms"] = ms(start)
        while True:
            event = await expect(ws, "transcript")
            at, text = ms(start), event["text"]
            if event["final"]:
                words = re.split(r"[ ,.!?]+", text.lower().strip(" ,.!?"))
                row.update(final_ms=at, transcript=masked(text), recognized=words == WORDS)
                require(at >= row["input_ms"] - 20, "Premature speech boundary.")
                require(row["recognized"], "ASR missed the exact command or question.")
                if not filtered:
                    require(row["partials"], "No partial speech evidence.")
                return
            require(not filtered, "Unexpected preliminary transcript from the final-only relay.")
            if text.strip():
                row["partials"].append([at, masked(text)])
                row.setdefault("first_partial_ms", at)
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        require(not isinstance(result, Exception), "Paced PCM feed failed.")


async def answer(ws, row, start, tts, *, receipt=PREVIEW):
    await expect(ws, "state", state="thinking")
    ident = await dispatch(ws, NEW)
    row["dispatch_ms"] = ms(start)
    await expect(ws, "metric", label="Model start")
    row["model_ms"] = ms(start)
    # Both lanes must start before either has reported completion.
    listening = False
    previous = ""
    while not (listening and "done_ms" in row and (not tts or "audible_pcm_ms" in row)):
        item = await packet(ws)
        at = ms(start)
        if isinstance(item, bytes):
            require(tts and "answer_ms" in row, "Unexpected reply audio.")
            row.setdefault("first_pcm_ms", at)
            if any(abs(value) > 120 for value in memoryview(item).cast("h")):
                row.setdefault("audible_pcm_ms", at)
        elif item["type"] == "action":
            require("done_ms" not in row and item["status"] == "done" and item["id"] == ident
                    and item["early"] is False and item["action"] == NEW and item["detail"] == receipt,
                    "Unexpected or unverified Chrome operation.")
            row["done_ms"] = at
        elif item["type"] == "reply":
            text = item["text"]
            require("reply_done_ms" not in row and not item.get("interrupted") and text.startswith(previous),
                    "Duplicate, revised or interrupted answer.")
            previous = text
            if item["final"]:
                row.update(reply_done_ms=at, answer_chars=len(text), on_topic=on_topic(text))
                require("answer_ms" in row and row["on_topic"], "Missing streamed gravity explanation.")
            elif text.strip():
                row.setdefault("answer_ms", at)
        else:
            require(item["type"] == "state" and item["state"] == "listening"
                    and not listening and "reply_done_ms" in row, "Unexpected work during answer.")
            listening = True
    for key in ("dispatch", "model", "done", "answer", "reply_done", "first_pcm", "audible_pcm"):
        if key + "_ms" in row:
            row["final_to_" + key + "_ms"] = round(row[key + "_ms"] - row["final_ms"], 2)
    return ident


async def trial(ws, pcm, row, tts, live):
    require(not live, "Preview required.")
    start = monotonic()
    await hear(ws, pcm, row, start)
    ident = await answer(ws, row, start, tts)
    await follow(ws, row, tts, ident)


async def follow(ws, row, tts, ident, *, receipt=PREVIEW):
    # Match the panel's completed-voice handoff. Stop would erase the pin.
    await send(ws, type="tts", enabled=False)
    await send(ws, type="mic", enabled=False)
    item = await packet(ws)
    while tts and isinstance(item, bytes):
        item = await packet(ws)
    require(isinstance(item, dict) and item["type"] == "mic" and item["enabled"] is False,
            "Expected mic release with no extra action.")
    await expect(ws, "state", state="idle")
    start = monotonic()
    await ws.send(json.dumps({"type": "text", "text": FOLLOW, "final": True}))
    await expect(ws, "clear_audio")
    await expect(ws, "state", state="hearing")
    await expect(ws, "transcript", text=FOLLOW, final=True)
    await expect(ws, "state", state="thinking")
    second = await dispatch(ws, RIGHT, ident)
    row["followup_ms"] = ms(start)
    await expect(ws, "action", id=second, action=RIGHT, early=False, status="done", detail=receipt)
    row["followup_done_ms"] = ms(start)
    for final in (False, True):
        reply = await expect(ws, "reply", text=receipt, final=final)
        require(not reply.get("interrupted"), "Interrupted follow-up.")
    await expect(ws, "state", state="idle")
    await send(ws, type="heartbeat", id=1)
    await expect(ws, "heartbeat", id=1)


async def preview(args, pcm, row, token, port, verify):
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"), RT_FORECASTS="0",
                   RT_REMOTE_MODEL="qwen", RT_REMOTE_API_KEY=token,
                   RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1")
        verify()
        child = await asyncio.create_subprocess_exec(
            args.binary.resolve(strict=True), "--launcher", cwd=home, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            await asyncio.wait_for(voice.session(child, pcm, row, args.tts, trial=trial), 35)
            verify()
        finally:
            child.stdin.close()
            try:
                await asyncio.wait_for(child.wait(), 4)
            finally:
                if child.returncode is None:
                    child.kill()
                    await child.wait()
        require(child.returncode == 0, "Preview helper exited abnormally.")


def run(args, row):
    pcm = recording(args)
    row.update(input_sha256=sha256(pcm).hexdigest(), input_ms=len(pcm) // 48)
    if args.write_clip:
        fd = os.open(args.write_clip, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(pcm)
        row["export_only"] = True
        return
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with ExitStack() as stack:
        if args.sandbox:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packaging/macos"))
            import connect

            def stop(*_):
                raise KeyboardInterrupt

            events = connect.signal_pipe(stack, stop)
            process, port = connect.tunnel(args.sandbox)
            stack.callback(connect.close, process)
            token = connect.read_token(process, lambda: None, events)
            monitor = connect.watch_ssh(process, events, stack)
            profile = connect.health(process, monitor, port, token, "qwen")

            def verify():
                connect.require_tunnel(process, monitor)
        else:
            port, token = args.port, credentials()
            client = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                client.request("GET", "/v1/health", headers={"Authorization": "Bearer " + token})
                response = client.getresponse()
                require(response.status == 200, "Private gateway unavailable.")
                body = json.loads(response.read(4097))
                require(body["status"] == "ready" and body["model"] == "qwen", "Expected private Qwen.")
                profile = body.get("profile")
            finally:
                client.close()

            def verify():
                pass
        require(profile in PRIVATE, "Expected a managed private Qwen profile.")
        row["profile"] = profile
        asyncio.run(preview(args, pcm, row, token, port, verify))


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    parser.add_argument("--tts", action="store_true")
    parser.add_argument("--port", type=int, default=9041)
    parser.add_argument("--sandbox")
    parser.add_argument("--write-clip", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--sha256")
    args = parser.parse_args()
    if not __debug__ or not 1 <= args.port <= 65535 or sys.platform not in ("linux", "darwin"):
        parser.error("Use Linux or macOS with assertions and a loopback port.")
    if (bool(args.clip) != (args.sha256 is not None)
            or args.clip and not re.fullmatch("[a-f0-9]{64}", args.sha256)
            or args.write_clip and (args.clip or args.tts)):
        parser.error("Export offline or replay with --clip and --sha256.")
    if sys.platform == "darwin":
        if not args.clip or not re.fullmatch("[a-z0-9]{16,48}", args.sandbox or "") or args.port != 9041:
            parser.error("Mac preview requires --sandbox ID --clip PATH --sha256 DIGEST.")
    elif args.sandbox is not None:
        parser.error("Use Linux on the gateway itself.")
    row = dict(reference=PROMPT, partials=[], tts=args.tts)
    try:
        run(args, row)
    except (Exception, KeyboardInterrupt) as exc:
        row["reason"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
        frame = exc.__traceback__
        while frame:
            if frame.tb_frame.f_code.co_filename == __file__:
                row["failed_line"] = frame.tb_lineno
            frame = frame.tb_next
    print(json.dumps(dict(row, passed="reason" not in row), separators=(",", ":")), flush=True)
    return int("reason" in row)


if __name__ == "__main__":
    sys.exit(main())
