"""Paced speech and window readback on a new private X11 desktop.

From desktop/ run python3 tests/window_voice.py /path/to/ggml-tiny.en.bin.
Requires the local-asr feature, Xvfb tools, XCalc, espeak-ng and sox.
No external service, physical microphone or existing display is used.
"""
import asyncio
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import websockets

from awareness_live import active, child, desktop, frame, placement, visible
from continuous_voice import audio
from desktop_awareness import Panel

TRIAL = [
    ("Open the calculator.", {"kind": "open_app", "app": "calculator"}, None),
    ("Move it to the top right.", {"kind": "snap_window", "app": "calculator", "layout": "top_right"},
     (720, 0, 720, 450)),
    ("Can you see my desktop?", {"kind": "list_windows"}, (720, 0, 720, 450)),
    ("Move window one to the left.", {"kind": "place_window", "target": "window 1", "layout": "left"},
     (0, 0, 720, 900)),
]


async def turn(ws, words, expected):
    frames = audio(words) + [bytes(960)] * 38
    start = time.monotonic()
    sent = 0
    progress = []

    async def play():
        nonlocal sent
        for i, chunk in enumerate(frames):
            await asyncio.sleep(max(0, start + i * .02 - time.monotonic()))
            await ws.send(chunk)
            sent += 1

    playback = asyncio.create_task(play())
    heard = final = operation = done = None
    try:
        while True:
            try:
                event = json.loads(await asyncio.wait_for(ws.recv(), 6))
            except asyncio.TimeoutError as error:
                if playback.done():
                    playback.result()
                raise AssertionError(
                    f"Speech stalled on {words!r}, sent {sent}/{len(frames)} frames, "
                    f"last events (ms, type, final) {progress[-8:]}"
                ) from error
            ms = round((time.monotonic() - start) * 1000, 2)
            progress.append((ms, event["type"], event.get("final")))
            assert event["type"] != "mic" or event["enabled"], "Capture ended before the final turn"
            assert event["type"] not in ("error", "speech_link"), event["type"]
            if event["type"] == "transcript" and event["final"]:
                assert final is None
                heard, final = event["text"], ms
            if event["type"] == "action":
                assert final is not None and not event["early"]
                assert event["action"] == expected, (words, heard, event["action"])
                if event["status"] == "running":
                    assert operation is None
                    operation = event["id"]
                else:
                    assert done is None and operation == event["id"] and event["status"] == "done"
                    done = ms
                    if expected["kind"] == "list_windows":
                        assert event["windows"] == [{"number": 1, "owner": "XCalc", "focused": True}]
            if event["type"] == "reply" and event["final"]:
                assert final is not None and done is not None, (words, heard, "No successful action")
                print(json.dumps(dict(words=words, heard=heard, final_ms=final,
                                      receipt_ms=done, tail_ms=round(done - final, 2))), flush=True)
                break
        await playback
    finally:
        playback.cancel()
        await asyncio.gather(playback, return_exceptions=True)


async def run(binary, model):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with tempfile.TemporaryDirectory() as folder:
        async with desktop(Path(folder).resolve()) as env:
            assert not visible(env, "XCalc") and not Path("/usr/bin/gnome-calculator").exists()
            async with child(dict(env, RT_WHISPER_MODEL=str(model)), binary,
                             "--launcher", "--live", pipes=True) as server:
                line = (await asyncio.wait_for(server.stdout.readline(), 8)).decode().strip()
                origin, _, token = line.partition("/#token=")
                assert origin.startswith("http://127.0.0.1:") and token
                async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                              close_timeout=1) as ws:
                    panel = Panel(ws)
                    await panel.send(type="auth", token=token)
                    await panel.expect("ready", live=True, local_asr=True, agent=False, remote=False)
                    await panel.send(type="mic", enabled=True)
                    await panel.expect("mic", enabled=True)
                    original = None
                    for words, expected, target in TRIAL:
                        await turn(ws, words, expected)
                        if original is None:
                            original = await active(env, "XCalc")
                            print("Initial Calculator frame", frame(env, original))
                        else:
                            await placement(env, original, target)
                server.stdin.close()
                assert await asyncio.wait_for(server.wait(), 4) == 0


if __name__ == "__main__":
    if not __debug__ or sys.platform != "linux" or len(sys.argv) != 2:
        sys.exit("Run with assertions enabled and the path to the test model on Linux.")
    helper = Path("target/release/realtime-desktop").resolve(strict=True)
    asyncio.run(asyncio.wait_for(run(helper, Path(sys.argv[1]).resolve(strict=True)), 35))
    print("Four synthetic speech commands and independent X11 readbacks passed.")
