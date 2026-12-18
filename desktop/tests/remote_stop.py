"""Opt-in paced Stop and re-arm probe for a private Linux GPU service."""
import asyncio
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic
import websockets

from continuous_voice import Check, audio, local_env, report, require, SILENCE


async def trial(ws, phrase, frames):
    await ws.send(json.dumps(dict(type="mic", enabled=True)))
    while True:
        item = json.loads(await asyncio.wait_for(ws.recv(), 3))
        if item["type"] == "mic" and item["enabled"]:
            break
        require(item["type"] in ("state", "tasks"), "unexpected event during re-arm")
    began = monotonic()

    async def play():
        for i, frame in enumerate(frames + [SILENCE] * 45):
            target = began + i * .02
            await asyncio.sleep(max(0, target - monotonic()))
            require(monotonic() - target < .25, "speech input scheduling overrun")
            await ws.send(frame)

    sender = asyncio.create_task(play())
    transcript = ""
    muted = cleared = None
    final = False
    try:
        while True:
            packet = await ws.recv()
            require(isinstance(packet, str), "unexpected audio after spoken stop")
            item = json.loads(packet)
            kind = item["type"]
            if kind == "transcript":
                transcript = item["text"].strip().lower().rstrip(".!?,")
                final = item["final"]
            elif kind == "mic" and not item["enabled"]:
                require(transcript in {"stop", "cancel", "stop now", "stop everything",
                                       "nevermind", "never mind"}, "microphone lost")
                muted = monotonic()
            elif kind == "clear_audio" and muted:
                cleared = monotonic()
            elif kind == "state" and item["state"] == "idle" and cleared:
                report(phrase=phrase, matched=transcript, final=final,
                       mic_off_ms=round(1000*(muted-began), 2), clear_ms=round(1000*(cleared-began), 2))
                return True
            elif kind in ("action", "error", "reply") or (kind == "state" and
                                                          item["state"] == "listening" and final):
                report(phrase=phrase, failed=True, heard=transcript[:80], final=final, event=kind)
                return False
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        if isinstance(result, Exception):
            raise result


async def session(binary, phrase, frames):
    with tempfile.TemporaryDirectory() as folder:
        app = await asyncio.create_subprocess_exec(str(binary), "--launcher", env=local_env(folder, remote=True),
                                                  stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                  stderr=asyncio.subprocess.DEVNULL)
        try:
            link = (await asyncio.wait_for(app.stdout.readline(), 5)).decode().strip()
            origin, _, token = link.partition("/#token=")
            require(token and re.fullmatch(r"http://127\.0\.0\.1:\d+", origin), "launcher unavailable")
            async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin,
                                          close_timeout=1) as ws:
                await ws.send(json.dumps(dict(type="auth", token=token)))
                ready = json.loads(await asyncio.wait_for(ws.recv(), 3))
                require(ready["remote"] and ready["live"] is False and ready["local_asr"] is False,
                        "expected remote preview")
                for _ in range(2):
                    if not await asyncio.wait_for(trial(ws, phrase, frames), 6):
                        return False
                return True
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 4)
            except asyncio.TimeoutError:
                app.kill()
                await app.wait()
                raise Check("launcher did not shut down")


async def main():
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"
    binary = Path("target/release/realtime-desktop").resolve(strict=True)
    phrases = ("Stop.", "Stop now.", "Cancel.", "Never mind.", "Stop everything.")
    results = [await session(binary, text, audio(text)) for text in phrases]
    report(phrases=len(results), passed_twice=sum(results))
    require(all(results), "at least one spoken interruption missed")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(main())
    except Exception as error:
        report(status="failed", reason=str(error) if isinstance(error, Check) else type(error).__name__)
        sys.exit(1)
    report(status="passed")
