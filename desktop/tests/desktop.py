"""End-to-end latency probe in a private Xvfb session. Called by desktop.sh."""
import asyncio
import json
import os
import subprocess
import sys
import time

import websockets


async def run(url, gateway=False):
    origin, _, token = url.strip().partition("/#token=")
    assert origin.startswith("http://127.0.0.1:") and token
    endpoint = origin.replace("http:", "ws:") + "/ws"

    async with websockets.connect(endpoint, origin=origin) as channel:
        async def send(**payload):
            await channel.send(json.dumps(payload))

        await send(type="auth", token=token)
        ready = json.loads(await channel.recv())
        assert ready["type"] == "ready" and ready["live"] and ready["agent"] is gateway
        assert ready["tts"] is gateway and ready["local_asr"] == bool(os.getenv("RT_WHISPER_MODEL"))
        spoken = gateway or ready["local_asr"]
        if gateway:
            assert ready["remote"] and ready["model"] == os.environ["RT_REMOTE_MODEL"]
            await send(type="tts", enabled=False)
        start = time.monotonic()

        def elapsed():
            return round((time.monotonic() - start) * 1000, 1)

        async def receive():
            event = json.loads(await asyncio.wait_for(channel.recv(), 6))
            assert event["type"] != "error", event
            if event["type"] in {"action", "transcript", "reply", "metric"}:
                print(elapsed(), event, flush=True)
            return event

        async def play():
            if gateway:
                from pathlib import Path
                from remote_action import feed, fixture
                await send(type="mic", enabled=True)
                await feed(channel, fixture(Path(os.environ["RT_TEST_PCM24"])), time.monotonic())
                return
            # Use a reproducible microphone stream at wall-clock rate. This is
            # synthetic audio and does not establish human speech accuracy.
            wav = subprocess.check_output([
                "espeak-ng", "-v", "en-us", "-s", "148", "--stdout",
                "Open the calculator and open the editor on the left."
            ])
            pcm = subprocess.check_output([
                "sox", "-t", "wav", "-", "-t", "raw", "-c", "1", "-r", "24000",
                "-b", "16", "-e", "signed-integer", "-L", "-"
            ], input=wav)
            pcm += bytes((-len(pcm)) % 960 + 960 * 32)
            await send(type="mic", enabled=True)
            began = time.monotonic()
            for offset in range(0, len(pcm), 960):
                await asyncio.sleep(max(0, began + offset / 48000 - time.monotonic()))
                await channel.send(pcm[offset:offset+960])

        first = final = boundary = None
        expected = [("open_app", "calculator"), ("open_app", "editor"), ("snap_window", "editor")]
        completed = []
        if spoken:
            playback = asyncio.create_task(play())
        else:
            await send(type="text", text="Open the calculator", final=False)
            await send(type="text", text="Open the calculator and open", final=False)
        while True:
            event = await receive()
            if event["type"] == "transcript":
                if " and" in event["text"].lower() and boundary is None:
                    boundary = elapsed()
                if event["final"]:
                    final = elapsed()
            if event["type"] == "action":
                assert event["status"] in {"running", "done"}, event
                if event["status"] != "done":
                    continue
                action = event["action"]
                completed.append((action["kind"], action["app"]))
                if first is None:
                    assert event["early"] and final is None
                    first = elapsed()
                    if gateway:
                        # Independent of the controller, verify an actual
                        # viewable window while the audio sender is active.
                        assert completed == [expected[0]] and not playback.done()
                        check = await asyncio.create_subprocess_exec(
                            "xdotool", "search", "--onlyvisible", "--class", "^XCalc$",
                            stdout=asyncio.subprocess.DEVNULL)
                        assert await check.wait() == 0
                        observed = elapsed()
                    if not spoken:
                        # The end of the request is deliberately withheld until
                        # the real window has appeared and the OS confirmed it.
                        await send(type="text", text="Open the calculator and open the editor on the left", final=True)
            if event["type"] == "reply" and event["final"]:
                break
        if spoken:
            await playback
            await send(type="mic", enabled=False)
        assert completed == expected, completed
        assert first < final and boundary is not None
        if gateway:
            assert first <= observed < final
            print("GATEWAY", json.dumps(dict(first_ms=first, visible_ms=observed,
                  boundary_ms=boundary, final_ms=final, actions=len(completed))))
        print(f"First confirmed window {first} ms, {first-boundary:.1f} ms after boundary transcript, "
              f"{final-first:.1f} ms before final transcript")
        await send(type="text", text="What's open?", final=True)
        while True:
            event = await receive()
            if event["type"] == "reply" and event["final"]:
                assert all(app in event["text"] for app in ["Editor", "Calculator"])
                break
        await send(type="stop")


if __name__ == "__main__":
    if not __debug__ or os.environ.get("RT_HOST_TEST") != "1" or not sys.platform.startswith("linux"):
        raise RuntimeError("Use tests/desktop.sh on a disposable Linux host.")
    gateway = sys.argv[2:] == ["--gateway"]
    if gateway and os.getenv("RT_REMOTE_BASE_URL") != "http://127.0.0.1:9041/v1":
        raise RuntimeError("Expected a private test gateway.")
    server = subprocess.Popen([sys.argv[1], "--live"], stdout=subprocess.PIPE, text=True)
    try:
        for line in server.stdout:
            if line.startswith("http://"):
                asyncio.run(asyncio.wait_for(run(line, gateway), timeout=25))
                break
        else:
            raise RuntimeError("No server link")
    finally:
        server.terminate()
        server.wait(timeout=5)
