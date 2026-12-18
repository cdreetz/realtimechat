"""One paced Piper → private Whisper → Chrome + Qwen question.

From desktop/ on a Prime host with the gateway listening on loopback:
    export RT_GATEWAY_TOKEN_FILE="$HOME/rt/gateway.token"
    export RT_PIPER_PYTHON="$HOME/rt/voice/bin/python"
    export RT_PIPER_MODEL="$HOME/rt/models/en_US-ljspeech-medium.onnx"
    python3 -B tests/chrome_voice.py --binary target/release/realtime-desktop --tts

Use RT_GATEWAY_TOKEN instead of the file for a manual gateway. The Linux
preview uses no device capture, speaker playback, approval or live desktop.
Run --write-clip PATH on Linux to export only the pinned synthetic input
without starting the app or contacting a gateway. Times in milliseconds
start at the first scheduled PCM frame, excluding fixture synthesis. Unknown
ASR words are masked. A final-only launch prints diagnostics and fails.

Mac tests reuse the pinned synthetic clip over a private loopback tunnel.
--mac-clip PATH stays in preview. Adding --allow-chrome starts a launch-only
helper and can open or focus Chrome. Leave that window open. Never use
untrusted speech, an untrusted gateway or a personal audio file.
"""
import argparse
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic
from unittest.mock import patch

import websockets

import heldout_voice as held
from continuous_voice import Check, SILENCE, require
from forecast_voice import credentials, ms, send
from remote_action import PREVIEW, feed
from launch_only import LAUNCHES


PROMPT = "Open Chrome and explain why the sky is blue during the day."
EXPECTED = PROMPT.lower().rstrip(".").split()
ACTION = {"kind": "chrome", "mode": "open"}
CLIP_SHA = "667058993eab0cf9e92e75c91ff3080d1749ec290a39ebcbea1ecbfbec7108ee"


def fixture():
    with patch.object(held, "CASES", [held.Case("question", PROMPT)]):
        audio = held.piper_audio()
    return b"".join(held.trimmed(PROMPT, audio))


def transcript(text):
    # Never serialize arbitrary words from a provider, headers or diagnostics.
    return re.sub(r"[^ ,.!?]+", lambda m: m[0] if m[0].lower() in EXPECTED else "[?]", text[:256])


def growing_question(previous, current):
    # In this specific clip the question can begin with just "explain".
    # Require the actual topic on the second observation, an unchanged
    # command, and strict growth immediately before the action.
    return (len(previous) >= 4 and current[:7] == EXPECTED[:7]
            and len(current) > len(previous) and current[:len(previous)] == previous)


async def event(ws):
    while True:
        raw = await asyncio.wait_for(ws.recv(), 10)
        if isinstance(raw, bytes):
            return raw
        item = json.loads(raw)
        if item["type"] == "tasks":
            require(item["items"] == [], "Unexpected background work.")
            continue
        require(item["type"] not in ("speech_link", "error"), "Speech or gateway failure.")
        return item


async def measure(ws, pcm, row, tts, live=False):
    previous = []
    growth = False
    operation = None
    listening = False
    start = monotonic()
    sender = asyncio.create_task(feed(ws, pcm + SILENCE * 60, start))
    try:
        while True:
            item = await event(ws)
            at = ms(start)
            if isinstance(item, bytes):
                require(tts and "first_reply_ms" in row and item and len(item) % 2 == 0,
                        "Unexpected output audio.")
                row.setdefault("first_pcm_ms", at)
                if any(abs(value) > 120 for value in memoryview(item).cast("h")):
                    row.setdefault("audible_pcm_ms", at)
            elif item["type"] == "transcript":
                require("hearing_ms" in row and "final_ms" not in row, "Unexpected utterance.")
                text = item["text"]
                words = re.findall("[a-z]+", text.lower())
                if item["final"]:
                    row.update(final_ms=at, transcript=transcript(text), recognized=words == EXPECTED)
                    require(at >= row["input_ms"] - 20, "Premature utterance boundary.")
                    sender.cancel()
                else:
                    row["partials"].append([at, transcript(text)])
                    growth = growing_question(previous, words)
                    if growth:
                        row.setdefault("first_growth_ms", at)
                    previous = words
            elif item["type"] == "action":
                require(item["action"] == ACTION and type(item["early"]) is bool,
                        "Unexpected action or Chrome mode.")
                if item["status"] == "running":
                    require(operation is None and type(item["id"]) is int and 0 < item["id"] < 2**53,
                            "Duplicate or invalid Chrome launch.")
                    operation = item["id"]
                    row.update(dispatch_ms=at, early=item["early"], partials_at_dispatch=len(row["partials"]),
                               growth_before_dispatch=growth and "final_ms" not in row)
                    require(item["early"] == ("final_ms" not in row), "Incorrect early flag.")
                else:
                    detail = item.get("detail")
                    verified = LAUNCHES["chrome"][2].get(detail) if live else "preview" if detail == PREVIEW else None
                    require(item["status"] == "done" and operation is not None and item["id"] == operation
                            and verified and item["early"] == row["early"]
                            and "done_ms" not in row, "Missing or duplicate Chrome receipt.")
                    row["receipt"] = verified
                    row["done_ms"] = at
            elif item["type"] == "metric":
                if item["label"] == "Model start":
                    row["model_starts_ms"].append(at)
            elif item["type"] == "reply":
                require("final_ms" in row and "reply_done_ms" not in row and not item.get("interrupted"),
                        "Premature, duplicate or interrupted answer.")
                if item["text"]:
                    row.setdefault("first_reply_ms", at)
                if item["final"]:
                    answer = item["text"].lower()
                    row.update(reply_done_ms=at, answer_chars=len(answer),
                               on_topic="blue" in answer and "chrome" not in answer
                               and any(cue in answer for cue in ("scatter", "rayleigh", "wavelength")))
            elif item["type"] == "state":
                if item["state"] == "hearing":
                    require("hearing_ms" not in row, "Duplicate utterance.")
                    row["hearing_ms"] = at
                elif item["state"] == "listening":
                    listening = True
                else:
                    require(item["state"] == "thinking", "Unexpected speech state.")
            else:
                require(item["type"] == "clear_audio" or
                        (item["type"] == "preview" and not item["actions"]), "Unexpected preview event.")
            if listening and "reply_done_ms" in row and (not tts or "audible_pcm_ms" in row):
                break
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        require(not isinstance(result, Exception), "Synthetic PCM sender failed.")

    # Drain to an ordered barrier. No second action, approval or completion
    # may hide behind queued output audio.
    await ws.send(json.dumps({"type": "stop"}))
    for kind, fields in [("mic", {"enabled": False}), ("clear_audio", {}), ("state", {"state": "idle"})]:
        item = await event(ws)
        while tts and kind == "mic" and isinstance(item, bytes):
            item = await event(ws)
        require(isinstance(item, dict) and item["type"] == kind and fields.items() <= item.items(),
                "Extra events or missing Stop acknowledgment.")

    final = row["final_ms"]
    for key in ("first_reply", "first_pcm", "audible_pcm"):
        if key + "_ms" in row:
            row["final_to_" + key + "_ms"] = round(row[key + "_ms"] - final, 2)
    if operation is not None:
        row["dispatch_before_final_ms"] = round(final - row["dispatch_ms"], 2)
    require(row["recognized"], "ASR missed the fixed command or question.")
    require("done_ms" in row, "No completed Chrome operation.")
    require(row["early"] and row["done_ms"] < final, "Missed early Chrome operation.")
    require(row["growth_before_dispatch"], "Chrome launched without two growing question partials.")
    require(len(row["model_starts_ms"]) == 1 and row["model_starts_ms"][0] >= final,
            "Expected one planner call after ASR final.")
    require(row["on_topic"], "Missing independent explanation of blue-light scattering.")


async def session(app, pcm, row, tts, live=False, trial=measure):
    line = await asyncio.wait_for(app.stdout.readline(), 6)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:[1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})\n", line)
    require(link, "Missing preview helper link.")
    origin, token = (part.decode("ascii") for part in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await send(ws, type="auth", token=token)
        ready = await event(ws)
        require(ready["type"] == "ready" and ready["live"] is live and ready["limited"] is live
                and (not live or ready["platform"] == "macos")
                and ready["remote"] is True and ready["agent"] is True and ready["voice"] is True
                and ready["model"] == "qwen" and ready["local_asr"] is False
                and ready["server_tasks"] is False and (not tts or ready["tts"] is True),
                "Expected private Qwen and speech in preview mode.")
        await send(ws, type="tts", enabled=tts)
        await send(ws, type="mic", enabled=True)
        mic = await event(ws)
        state = await event(ws)
        require(mic["type"] == "mic" and mic["enabled"] is True
                and state["type"] == "state" and state["state"] == "listening",
                "Recognizer did not start.")
        await trial(ws, pcm, row, tts, live)


async def run(args, row):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    token = credentials()
    if args.mac_clip:
        with args.mac_clip.open("rb") as stream:
            pcm = stream.read(48000 * 10)
        require(sha256(pcm).hexdigest() == CLIP_SHA, "Unrecognized speech fixture.")
    else:
        pcm = fixture()
    row.update(input_ms=len(pcm) // 48, input_sha256=sha256(pcm).hexdigest())
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"), RT_REMOTE_MODEL="qwen",
                   RT_REMOTE_BASE_URL=f"http://127.0.0.1:{args.port}/v1", RT_REMOTE_API_KEY=token)
        modes = ["--launch-only"] if args.allow_chrome else []
        app = await asyncio.create_subprocess_exec(
            args.binary.resolve(strict=True), "--launcher", *modes, env=env, cwd=home,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            await asyncio.wait_for(session(app, pcm, row, args.tts, args.allow_chrome), 30)
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 4)
            finally:
                if app.returncode is None:
                    app.kill()
                    await app.wait()
        require(app.returncode == 0, "Preview helper exited abnormally.")


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    parser.add_argument("--port", type=int, default=9041)
    parser.add_argument("--tts", action="store_true", help="Require audible reply PCM, without playback.")
    parser.add_argument("--mac-clip", type=Path, help="Pinned Linux-generated test PCM for a Mac helper.")
    parser.add_argument("--allow-chrome", action="store_true", help="Open or focus Chrome on this Mac.")
    parser.add_argument("--write-clip", type=Path, help="Export a synthetic fixture on Linux, then exit.")
    args = parser.parse_args()
    if not __debug__ or not 1 <= args.port <= 65535:
        parser.error("Use assertions and a valid loopback gateway port.")
    if args.mac_clip or args.allow_chrome:
        if sys.platform != "darwin" or not args.mac_clip or args.write_clip:
            parser.error("Use --mac-clip on a Mac for this option.")
    elif sys.platform != "linux":
        parser.error("Use Linux to generate speech or supply --mac-clip on a Mac.")
    row = dict(reference=PROMPT, partials=[], model_starts_ms=[], tts=args.tts)
    try:
        if args.write_clip:
            pcm = fixture()
            require(sha256(pcm).hexdigest() == CLIP_SHA, "Unexpected fixture digest.")
            with args.write_clip.open("xb") as stream:
                stream.write(pcm)
            print(json.dumps(dict(input_sha256=CLIP_SHA, input_ms=len(pcm) // 48)))
            return 0
        asyncio.run(run(args, row))
    except (Exception, KeyboardInterrupt) as exc:
        row["reason"] = str(exc) if isinstance(exc, Check) else "Chrome voice probe failed."
        frame = exc.__traceback__
        while frame:
            if frame.tb_frame.f_code.co_filename == __file__:
                row["failed_line"] = frame.tb_lineno
            frame = frame.tb_next
    print(json.dumps(dict(row, passed="reason" not in row), separators=(",", ":")))
    return int("reason" in row)


if __name__ == "__main__":
    sys.exit(main())
