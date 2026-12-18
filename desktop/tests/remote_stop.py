"""Paced Stop and re-arm probe for a private Linux GPU service.

For a Mac preview, generate clips with --write-clips DIR on Debian 12
with eSpeak NG and SoX. Copy that directory and use --clips DIR --binary
HELPER on the Mac. Accept only the five pinned synthetic recordings.

--timing measures controller receipt relative to the first synthetic frame
send, excluding re-arm. hearing_ms includes VAD onset. first_partial_ms is
null for a final-only recognition. matched_ms is the transcript immediately
responsible for the verified spoken Stop. exact_phrase distinguishes an
early "Stop" on a longer request without exposing a hypothesis. clear_ms
measures receipt of the clear-audio instruction. It excludes any time for
the playback device to drain.

Use --timing --prepare-ms 250 to simulate permission latency on a helper
advertising private microphone preparation. prepare_to_mic_enabled_ms
includes the delay and ends at the helper's acknowledgement. This does
not prove the upstream socket is ready. Omit --prepare-ms for the legacy
control. A zero delay still sends both preparation and start.
"""
import argparse
import asyncio
import hashlib
from itertools import count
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
STOP_PHRASES = frozenset(("stop", "cancel", "stop now", "stop everything", "nevermind", "never mind"))
REQUESTS = count(1)


def check_clip(raw, digest):
    require(hashlib.sha256(raw).hexdigest() == digest, "unexpected Stop clip")
    return [raw[n:n + FRAME] for n in range(0, len(raw), FRAME)]


def timing_fields(attempt, began, hearing, partial, matched, muted, cleared):
    def delta(start, end):
        return round(1000 * (end - start), 2) if start is not None and end is not None else None

    return dict(attempt=attempt, hearing_ms=delta(began, hearing),
                first_partial_ms=delta(began, partial), matched_ms=delta(began, matched),
                mic_off_ms=delta(began, muted), clear_ms=delta(began, cleared),
                hearing_to_first_partial_ms=delta(hearing, partial),
                first_partial_to_match_ms=delta(partial, matched),
                hearing_to_match_ms=delta(hearing, matched),
                match_to_mic_off_ms=delta(matched, muted), mic_off_to_clear_ms=delta(muted, cleared))


async def trial(ws, phrase, frames, *, timing=False, attempt=1, prepare_ms=None, ready=None):
    require(phrase in dict(CLIPS) and frames, "expected a synthetic Stop case")
    if prepare_ms is None:
        await ws.send(json.dumps(dict(type="mic", enabled=True)))
    else:
        require(timing and type(prepare_ms) is int and 0 <= prepare_ms <= 1000,
                "preparation needs timing and a delay of 0 to 1000 ms")
        require(ready and ready.get("type") == "ready" and ready.get("remote") is True
                and ready.get("live") is False and ready.get("local_asr") is False
                and ready.get("voice") is True and ready.get("mic_prepare") is True,
                "expected private preview with microphone preparation")
        request = next(REQUESTS)
        prepared = monotonic()
        await ws.send(json.dumps(dict(type="mic_prepare", id=request)))
        await asyncio.sleep(prepare_ms / 1000)
        granted = monotonic()
        await ws.send(json.dumps(dict(type="mic_start", id=request)))
    while True:
        item = json.loads(await asyncio.wait_for(ws.recv(), 3))
        if item["type"] == "mic" and item["enabled"] is True:
            break
        require(item["type"] in ("state", "tasks"), "unexpected event during re-arm")
    began = monotonic()
    # Time the first send directly, outside any sender task scheduling.
    if timing:
        await ws.send(frames[0])
    preparation = {}
    if prepare_ms is not None:
        preparation = dict(prepare_ms=prepare_ms, prepare_to_mic_enabled_ms=round(1000 * (began - prepared), 2),
                           start_to_mic_enabled_ms=round(1000 * (began - granted), 2))

    async def play():
        for i, frame in enumerate(frames + [SILENCE] * 45):
            if timing and i == 0:
                continue
            target = began + i * .02
            await asyncio.sleep(max(0, target - monotonic()))
            require(monotonic() - target < .25, "speech input scheduling overrun")
            await ws.send(frame)

    sender = asyncio.create_task(play())
    transcript = ""
    hearing = partial = matched = None
    muted = cleared = None
    final = False
    try:
        while True:
            packet = await ws.recv()
            now = monotonic() if timing else None
            require(isinstance(packet, str), "unexpected audio after spoken stop")
            item = json.loads(packet)
            kind = item["type"]
            if timing:
                require(kind != "speech_link" and not (kind == "mic" and item["enabled"] is not False),
                        "unexpected recognizer restart")
                if muted is not None:
                    require((kind == "clear_audio" and cleared is None)
                            or (kind == "state" and item["state"] == "idle" and cleared is not None),
                            "unexpected event after microphone shutdown")
            if timing and kind == "state" and item["state"] == "hearing":
                require(hearing is None, "unexpected second utterance")
                hearing = now
            elif kind == "transcript":
                if timing:
                    require(hearing is not None and matched is None and not final,
                            "transcript outside the measured utterance")
                text = item["text"].strip()
                transcript = text.lower().rstrip(".!?,")
                final = item["final"]
                require(type(final) is bool, "malformed transcript")
                if timing:
                    if not final and text and partial is None:
                        partial = now
                    if transcript in STOP_PHRASES:
                        matched = now
            elif kind == "mic" and not item["enabled"]:
                require(transcript in STOP_PHRASES, "microphone lost")
                require(item.get("reason") == "spoken_stop" and item.get("phrase") == transcript,
                        "missing or stale spoken Stop reason")
                muted = now if timing else monotonic()
            elif kind == "clear_audio" and muted is not None:
                cleared = now if timing else monotonic()
            elif kind == "state" and item["state"] == "idle" and cleared is not None:
                if timing:
                    report(phrase=phrase, final=final, reason_confirmed=True,
                           exact_phrase=transcript == phrase.lower().rstrip(".!?,"),
                           **preparation,
                           **timing_fields(attempt, began, hearing, partial, matched, muted, cleared))
                else:
                    report(phrase=phrase, matched=transcript, final=final, reason_confirmed=True,
                           mic_off_ms=round(1000*(muted-began), 2), clear_ms=round(1000*(cleared-began), 2))
                return True
            elif kind in ("action", "error", "reply") or (kind == "state" and
                                                          item["state"] == "listening" and final):
                fields = (timing_fields(attempt, began, hearing, partial, matched, muted, cleared)
                          if timing else dict(heard="[redacted]" if transcript else ""))
                report(phrase=phrase, failed=True, final=final, event=kind, **preparation, **fields)
                return False
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        if isinstance(result, Exception):
            raise result


async def session(binary, phrase, frames, *, timing=False, prepare_ms=None):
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
                for attempt in (1, 2):
                    turn = trial(ws, phrase, frames, timing=timing, attempt=attempt,
                                 prepare_ms=prepare_ms, ready=ready)
                    if not await asyncio.wait_for(turn, 6 + (prepare_ms or 0) / 1000):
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


async def main(binary, clips, *, timing=False, prepare_ms=None):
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
    results = [await session(binary, text, frames, timing=timing, prepare_ms=prepare_ms)
               for text, frames in phrases]
    report(phrases=len(results), passed_twice=sum(results))
    require(all(results), "at least one spoken interruption missed")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    parser.add_argument("--timing", action="store_true", help="Report private per-stage Stop timings.")
    parser.add_argument("--prepare-ms", type=int, metavar="DELAY",
                        help="With --timing, prepare the private connection 0–1000 ms before mic start.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--clips", type=Path)
    group.add_argument("--write-clips", type=Path)
    args = parser.parse_args()
    if args.write_clips and args.timing:
        parser.error("--timing requires a preview session")
    if args.prepare_ms is not None and (not args.timing or not 0 <= args.prepare_ms <= 1000):
        parser.error("--prepare-ms requires --timing and an integer from 0 to 1000")
    try:
        if args.write_clips:
            data = [b"".join(check_clip(b"".join(audio(text)), digest)) for text, digest in CLIPS]
            args.write_clips.mkdir(mode=0o700)
            for i, raw in enumerate(data):
                (args.write_clips / f"{i}.pcm").write_bytes(raw)
            report(clips_written=len(data))
            sys.exit(0)
        asyncio.run(main(args.binary, args.clips, timing=args.timing, prepare_ms=args.prepare_ms))
    except Exception as error:
        report(status="failed", reason=str(error) if isinstance(error, Check) else type(error).__name__)
        sys.exit(1)
    report(status="passed")
