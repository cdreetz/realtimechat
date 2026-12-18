"""Paced continuous speech through the release server, including a 45s crossing."""
import argparse
from array import array
import asyncio
import json
import os
from pathlib import Path
import subprocess
import time

import websockets

# A continuous narrative. No command, cloud, desktop or microphone is enabled.
TEXT = """The red bicycle was waiting outside the library when the rain began.
I wanted to get to the station before the next train arrived.
There was a small coffee shop on the other side of the bridge.
The woman at the counter was reading a book about the mountains.
Her train would leave in an hour and she had plenty of time.
We decided to walk along the river until we saw the market.
A group of musicians started playing at the corner of the square.
The people in the crowd were dancing and singing together.
At noon the sun came out and all the windows were shining.
My friend called to tell me that our tickets were ready.
We picked up our bags and followed the signs to the platform.
The guard checked our tickets and pointed to the empty seats.
There was a wonderful view of the hills from the carriage.
Our journey finished at the old castle near the ocean."""


def fixture():
    samples = array("h", [0] * 2400)
    for line in TEXT.splitlines():
        wav = subprocess.check_output(["espeak-ng", "-s", "147", "-v", "en-us", "--stdout", line])
        raw = subprocess.check_output(["sox", "-t", "wav", "-", "-t", "raw", "-r", "24000",
                                       "-c", "1", "-b", "16", "-e", "signed-integer", "-L", "-"], input=wav)
        part = array("h", raw)
        voiced = [i for i, value in enumerate(part) if abs(value) > 160]
        samples.extend(part[max(0, voiced[0] - 240):voiced[-1]+240])
        samples.extend([0] * 4320)
    assert len(samples) > 45 * 24000
    samples.extend([0] * ((-len(samples)) % 480 + 55 * 480))
    return samples.tobytes()


async def stream(url, pcm):
    origin, _, token = url.partition("/#token=")
    async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
        await ws.send(json.dumps(dict(type="auth", token=token)))
        info = json.loads(await ws.recv())
        assert info["local_asr"] and not info["live"] and not info["agent"]
        await ws.send(json.dumps(dict(type="mic", enabled=True)))
        start = time.monotonic()

        async def feed():
            for off in range(0, len(pcm), 960):
                await asyncio.sleep(max(0, start + off / 48000 - time.monotonic()))
                await ws.send(pcm[off:off+960])
            await ws.send(json.dumps(dict(type="mic", enabled=False)))

        sender = asyncio.create_task(feed())
        finals = []
        partials = 0
        last_ms = 0
        while True:
            msg = json.loads(await ws.recv())
            assert msg["type"] not in {"error", "action"}, msg
            if msg["type"] == "mic" and not msg["enabled"]:
                break
            if msg["type"] == "transcript":
                last_ms = round((time.monotonic() - start) * 1000)
                if msg["final"]:
                    finals.append(msg["text"].lower())
                    print(last_ms, "final", msg["text"], flush=True)
                else:
                    partials += 1
                    if partials % 20 == 0:
                        print(last_ms, "partial", partials, "length", len(msg["text"]), flush=True)
        await sender
        assert len(finals) == 1 and last_ms > 45000 and partials > 35
        text = finals[0]
        anchors = ("library", "station", "mountains", "river", "market", "square", "tickets", "platform", "castle", "ocean")
        matches = [word for word in anchors if word in text]
        assert "library" in matches and "ocean" in matches and len(matches) >= 8, matches
        print(json.dumps(dict(pcm_ms=len(pcm)//48, final_ms=last_ms, partials=partials,
                              finals=len(finals), matched=len(matches), anchors=len(anchors))))


async def main(args):
    pcm = fixture()
    proc = await asyncio.create_subprocess_exec(args.binary, "--launcher", stdin=-1, stdout=-1,
        env={"PATH": os.environ["PATH"], "RT_WHISPER_MODEL": str(Path(args.model).resolve())})
    try:
        url = (await asyncio.wait_for(proc.stdout.readline(), 20)).decode().strip()
        await asyncio.wait_for(stream(url, pcm), len(pcm)/48000 + 15)
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    asyncio.run(main(parser.parse_args()))
