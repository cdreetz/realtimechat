"""Paced Stop and re-arm probe for a private Linux GPU service.

For a Mac preview, generate clips with --write-clips DIR on Debian 12
with eSpeak NG and SoX. Copy that directory and use --clips DIR --binary
HELPER on the Mac. Accept only the five pinned synthetic recordings.
"""
import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic
import websockets

from continuous_voice import Check, audio, local_env, report, require, FRAME, SILENCE


CLIPS = (
    ("Stop.", "bf9c732fea58157457af00200e33f669c9ae4d5fb175a1a4fb9b03710e0bee53"),
    ("Stop now.", "84a9beeefbbaad45df8b8176aa882d106c729d7695bb20839bf96a9c16edbdd4"),
    ("Cancel.", "136f8d5869dcfe339e52280bc0390738696f1cba1aea57d83ac9f23ed5b38f39"),
    ("Never mind.", "e9925268a1771df2c657c09dd00e51e65e3cff30f8abd9e24e8f4b9facfbdd67"),
    ("Stop everything.", "31b6f66d59c166642748f3bf739804ca308a39d5d5ba4441fda62e7b17c2602e"),
)


def check_clip(raw, digest):
    require(hashlib.sha256(raw).hexdigest() == digest, "unexpected Stop clip")
    return [raw[n:n + FRAME] for n in range(0, len(raw), FRAME)]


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
                require(item.get("reason") == "spoken_stop" and item.get("phrase") == transcript,
                        "missing or stale spoken Stop reason")
                muted = monotonic()
            elif kind == "clear_audio" and muted:
                cleared = monotonic()
            elif kind == "state" and item["state"] == "idle" and cleared:
                report(phrase=phrase, matched=transcript, final=final, reason_confirmed=True,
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


async def main(binary, clips):
    os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"
    binary = binary.resolve(strict=True)
    phrases = []
    for i, (phrase, digest) in enumerate(CLIPS):
        if clips is None:
            frames = audio(phrase)
        else:
            path = clips / f"{i}.pcm"
            require(path.is_file() and path.stat().st_size <= 6 * 48000, "invalid Stop clip")
            frames = check_clip(path.read_bytes(), digest)
        phrases.append((phrase, frames))
    results = [await session(binary, text, frames) for text, frames in phrases]
    report(phrases=len(results), passed_twice=sum(results))
    require(all(results), "at least one spoken interruption missed")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clips", type=Path)
    group.add_argument("--write-clips", type=Path)
    args = parser.parse_args()
    try:
        if args.write_clips:
            data = [b"".join(check_clip(b"".join(audio(text)), digest)) for text, digest in CLIPS]
            args.write_clips.mkdir(mode=0o700)
            for i, raw in enumerate(data):
                (args.write_clips / f"{i}.pcm").write_bytes(raw)
            report(clips_written=len(data))
            sys.exit(0)
        asyncio.run(main(args.binary, args.clips))
    except Exception as error:
        report(status="failed", reason=str(error) if isinstance(error, Check) else type(error).__name__)
        sys.exit(1)
    report(status="passed")
