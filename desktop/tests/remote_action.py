"""Paced preview of “Open the calculator and open the editor on the left.”

Run python3 tests/remote_action.py HELPER PCM_FILE with RT_REMOTE_* pointing
at a private loopback tunnel. No device capture, playback or desktop access.
Timings start at the first synthetic 20 ms frame sent to the packaged helper.
Use --expect-recovery only with a server that drops the first ASR connection
immediately after sending its first nonempty partial. In that mode the normal
action timings start with a fresh recording after recovery on the same mic grant.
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


# Debian 12, espeak-ng -v en-us -s 148, then sox -D to 24 kHz s16le mono.
SHA256 = "071dd1ab5ca901f7b0957f9eca6d54db9fef962fa3c62a878f8735de06857c41"
FRAME = 960
PREVIEW = "Preview only. No desktop changes."
EXPECTED = [
    dict(kind="open_app", app="calculator"),
    dict(kind="open_app", app="editor"),
    dict(kind="snap_window", app="editor", layout="left"),
]


class Check(Exception):
    """Use fixed messages only. No paths, transcripts, keys or provider responses."""


def require(condition, reason):
    if not condition:
        raise Check(reason)


def fixture(path):
    require(path.is_file() and path.stat().st_size == 178554, "Expected the pinned action recording.")
    pcm = path.read_bytes()
    require(hashlib.sha256(pcm).hexdigest() == SHA256, "Unexpected action recording digest.")
    return pcm + bytes(-len(pcm) % FRAME + 50 * FRAME)


async def event(ws):
    packet = await asyncio.wait_for(ws.recv(), 8)
    require(isinstance(packet, str), "Unexpected playback audio.")
    item = json.loads(packet)
    require(item["type"] != "error", "Helper or gateway reported an error.")
    if item["type"] == "tasks":
        require(item["items"] == [], "Unexpected background work.")
    return item


async def feed(ws, sample, start):
    for offset in range(0, len(sample), FRAME):
        target = start + offset / 48000
        await asyncio.sleep(max(0, target - monotonic()))
        require(monotonic() - target < 0.25, "Synthetic input scheduling overrun.")
        await ws.send(sample[offset:offset + FRAME])


async def enable_mic(ws):
    await ws.send(json.dumps(dict(type="tts", enabled=False)))
    await ws.send(json.dumps(dict(type="mic", enabled=True)))
    item = await event(ws)
    while item["type"] == "tasks":
        item = await event(ws)
    require(item["type"] == "mic" and item["enabled"] is True, "Recognizer did not start.")


async def recover(ws, sample):
    partial = None

    async def until_link(expected):
        nonlocal partial
        while True:
            item = await event(ws)
            kind = item["type"]
            if kind == "speech_link":
                require(item["state"] == expected, "Unexpected speech recovery transition.")
                return monotonic()
            if kind == "transcript" and expected == "reconnecting":
                require(not item["final"] and partial is None, "Unexpected transcript before speech loss.")
                if item["text"].strip():
                    partial = monotonic()
            elif kind == "preview":
                require(expected == "reconnecting" or not item["actions"], "Stale preview during recovery.")
            elif kind == "state":
                require(expected == "reconnecting" or item["state"] != "hearing",
                        "Speech resumed without a fresh recording.")
            else:
                require(kind in {"clear_audio", "metric", "tasks"}, "Unexpected output during speech recovery.")

    start = monotonic()
    sender = asyncio.create_task(feed(ws, sample, start))
    try:
        lost = await asyncio.wait_for(until_link("reconnecting"), 8)
        require(partial is not None, "Speech disconnected before the first nonempty partial.")
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        if isinstance(result, Exception):
            raise result

    waiting = await asyncio.wait_for(until_link("waiting"), 4)
    quiet = monotonic()
    sender = asyncio.create_task(feed(ws, bytes(40 * FRAME), quiet))
    try:
        ready = await asyncio.wait_for(until_link("ready"), 3)
        # The first of 30 required 20 ms frames is sent at time zero.
        require(ready - quiet >= 0.57, "Speech resumed before fresh quiet.")
        await sender
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    return dict(recovery_first_partial_ms=round((partial - start) * 1000, 2),
                recovery_loss_ms=round((lost - partial) * 1000, 2),
                recovery_reconnect_ms=round((waiting - lost) * 1000, 2),
                recovery_quiet_ms=round((ready - quiet) * 1000, 2),
                recovery_ready_ms=round((ready - lost) * 1000, 2))


class PartialTrace:
    """Identify fixed markers by one-based nonempty partial number, without retaining text."""

    def __init__(self):
        self.times = []
        self.target = self.conjunction = None

    def observe(self, now, text):
        if not text.strip():
            return
        self.times.append(now)
        words = re.findall(r"[a-z]+", text.lower())
        if "calculator" in words:
            self.target = self.target or len(self.times)
            if "and" in words[words.index("calculator") + 1:]:
                self.conjunction = self.conjunction or len(self.times)

    def result(self, start):
        times = [round((at - start) * 1000, 2) for at in self.times]
        require(bool(times), "No nonempty partials.")
        return dict(partials=len(times), partial_ms=times, first_partial_ms=times[0],
                    first_calculator_partial=self.target,
                    first_calculator_and_partial=self.conjunction,
                    first_calculator_ms=times[self.target - 1] if self.target else None,
                    first_calculator_and_ms=times[self.conjunction - 1] if self.conjunction else None)


async def measure(ws, sample):
    first = final = running = dispatched = at_dispatch = None
    trace = PartialTrace()
    completed = set()
    hearing = False
    start = monotonic()
    sender = asyncio.create_task(feed(ws, sample, start))
    try:
        # Receive concurrently, including during trailing silence. Waiting for
        # the sender first would measure the clip length instead of overlap.
        while True:
            item = await event(ws)
            now = monotonic()
            kind = item["type"]
            if kind == "state" and item["state"] == "hearing":
                require(not hearing, "Unexpected second utterance.")
                hearing = True
            elif kind == "transcript":
                require(hearing and final is None, "Transcript outside the measured utterance.")
                if item["final"]:
                    require(first and item["text"].strip(), "No preview completed before final.")
                    final = now
                else:
                    trace.observe(now, item["text"])
            elif kind == "action":
                require(bool(trace.times), "Action preceded the fresh partial.")
                index = len(completed)
                require(index < len(EXPECTED) and item["action"] == EXPECTED[index],
                        "Unexpected action or order.")
                identity = item["id"], item["early"]
                if item["status"] == "running":
                    require(running is None and item["id"] not in completed, "Duplicate action.")
                    running = identity
                    if dispatched is None:
                        dispatched, at_dispatch = now, trace.times[-1]
                else:
                    require(item["status"] == "done" and identity == running and item["detail"] == PREVIEW,
                            "Action did not complete in preview.")
                    if first is None:
                        require(not final and item["early"] is True, "First action was not early.")
                        first = now
                    completed.add(item["id"])
                    running = None
            elif kind == "reply":
                require(final and not running and len(completed) == len(EXPECTED),
                        "Reply preceded the expected preview actions.")
                if item["final"]:
                    require(item["text"] == PREVIEW, "Unexpected preview result.")
                    break
            else:
                require(kind in {"state", "metric", "preview", "clear_audio", "tasks"},
                        "Unexpected session transition.")
        await sender
    finally:
        sender.cancel()
        await asyncio.gather(sender, return_exceptions=True)

    # Drain to an ordered Stop acknowledgement so a late fourth action or a
    # second utterance cannot go unnoticed while trailing silence was sent.
    await ws.send(json.dumps(dict(type="stop")))
    for kind, fields in [("mic", {"enabled": False}), ("clear_audio", {}), ("state", {"state": "idle"})]:
        item = await event(ws)
        while item["type"] == "state" and item["state"] == "listening":
            item = await event(ws)
        require(item["type"] == kind and fields.items() <= item.items(), "Unexpected event during Stop.")
    require(first < final, "No measured speech overlap.")
    require(trace.times[0] <= at_dispatch <= dispatched <= first, "Missing first dispatch.")

    return dict(**trace.result(start),
                last_partial_before_dispatch_ms=round((at_dispatch - start) * 1000, 2),
                first_dispatch_ms=round((dispatched - start) * 1000, 2),
                partial_to_dispatch_ms=round((dispatched - at_dispatch) * 1000, 2),
                dispatch_to_done_ms=round((first - dispatched) * 1000, 2),
                first_preview_done_ms=round((first - start) * 1000, 2),
                final_ms=round((final - start) * 1000, 2),
                before_final_ms=round((final - first) * 1000, 2),
                actions=len(completed))


async def session(app, sample, model, expect_recovery):
    line = (await asyncio.wait_for(app.stdout.readline(), 6)).decode("ascii").strip()
    link = re.fullmatch(r"(http://127\.0\.0\.1:[1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})", line)
    require(link, "Missing private helper link.")
    origin, token = link.groups()
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await ws.send(json.dumps(dict(type="auth", token=token)))
        ready = await event(ws)
        require(ready["type"] == "ready" and ready["live"] is False and ready["remote"] is True
                and ready["local_asr"] is False and ready["voice"] is True and ready["model"] == model,
                "Expected private-server preview mode.")
        await enable_mic(ws)
        result = await recover(ws, sample) if expect_recovery else {}
        result.update(await measure(ws, sample))
        return result


async def run(helper, audio, expect_recovery=False):
    sample = fixture(audio)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    env = {key: os.getenv(key, "") for key in ("RT_REMOTE_BASE_URL", "RT_REMOTE_MODEL", "RT_REMOTE_API_KEY")}
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1/?", env["RT_REMOTE_BASE_URL"])
    require(all(env.values()) and match and int(match[1]) <= 65535, "Set RT_REMOTE_* for a loopback tunnel.")
    with tempfile.TemporaryDirectory() as home:
        env.update(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"))
        app = await asyncio.create_subprocess_exec(
            str(helper.resolve(strict=True)), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            result = await asyncio.wait_for(
                session(app, sample, env["RT_REMOTE_MODEL"], expect_recovery),
                40 if expect_recovery else 25)
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 4)
            except asyncio.TimeoutError:
                app.kill()
                await asyncio.wait_for(app.wait(), 2)
                raise Check("Helper did not exit on launcher EOF.") from None
        require(app.returncode == 0, "Preview helper exited abnormally.")
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("helper", type=Path)
    parser.add_argument("audio", type=Path)
    parser.add_argument("--expect-recovery", action="store_true",
                        help="Require a deliberate disconnect after the first nonempty ASR partial.")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(asyncio.run(run(args.helper, args.audio, args.expect_recovery)), separators=(",", ":")))
    except Check as error:
        sys.exit(str(error))
    except asyncio.TimeoutError:
        sys.exit("Preview action test timed out.")
    except Exception:
        sys.exit("Preview action test failed. Check the helper and private tunnel.")
