"""Time cold, warm and interrupted Piper turns against the Rust preview app."""
import argparse
import asyncio
import json
import os
from pathlib import Path
import re
from statistics import median
import tempfile
from time import perf_counter

import websockets


async def send(ws, **obj):
    await ws.send(json.dumps(obj))


async def receive(ws):
    msg = await ws.recv()
    if isinstance(msg, bytes):
        assert len(msg) and len(msg) % 2 == 0
        return {"type": "pcm"}
    event = json.loads(msg)
    assert event["type"] != "error", "Local speech failed"
    return event


async def turn(ws, interrupt=False):
    started = perf_counter()
    await send(ws, type="text", text="open calculator", final=True)
    final = first = None
    announced = False
    while first is None or final is None:
        msg = await receive(ws)
        kind = msg["type"]
        if kind == "reply" and msg["final"]:
            assert msg["text"] == "Preview only. No desktop changes."
            final = perf_counter()
            if interrupt:
                # The first committed phrase has entered the local voice queue.
                await asyncio.sleep(0.005)
                break
        if kind == "metric" and msg["label"] == "First audio":
            announced = True
        if kind == "pcm":
            assert announced, "PCM from an earlier turn crossed the stop"
            if first is None:
                first = perf_counter()
    if not interrupt:
        # Let both preview sentences finish synthesizing before timing reuse.
        while True:
            try:
                await asyncio.wait_for(receive(ws), 0.25)
            except asyncio.TimeoutError:
                break
    stop = perf_counter()
    await send(ws, type="stop")
    while (await receive(ws))["type"] != "clear_audio":
        pass
    if interrupt:
        return (perf_counter() - stop) * 1000
    return (first - started) * 1000


async def run(args):
    with tempfile.TemporaryDirectory() as home:
        env = {"HOME": home, "RT_PIPER_TIMINGS": "1", "RT_PIPER_MODEL": args.model,
               "RT_PIPER_PYTHON": args.python}
        app = await asyncio.create_subprocess_exec(
            str(Path(args.binary).resolve()), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
        )
        try:
            link = (await app.stdout.readline()).decode().strip()
            origin, _, token = link.partition("/#token=")
            assert origin.startswith("http://127.0.0.1:") and token, "No preview session"
            async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
                await send(ws, type="auth", token=token)
                ready = await receive(ws)
                assert ready["type"] == "ready" and ready["tts"] and not ready["live"] and not ready["agent"]
                await send(ws, type="tts", enabled=True)
                cold = await turn(ws)
                hot, stops, recover = [], [], []
                for _ in range(args.rounds):
                    hot.append(await turn(ws))
                    stops.append(await turn(ws, interrupt=True))
                    recover.append(await turn(ws))
            app.stdin.close()
            _, stderr = await asyncio.wait_for(app.communicate(), 5)
            assert app.returncode == 0, "Launcher did not exit cleanly"
            lines = [line for line in stderr.splitlines() if line.startswith(b"piper ")]
            assert lines, "No Piper metrics"
            assert all(re.fullmatch(
                rb"piper (ready_ms=\d+|queue_ms=\d+ synth_ms=\d+ phrase_to_pcm_ms=\d+|"
                rb"cancelled=true drained=(true|false))", line
            ) for line in lines), "Unexpected Piper diagnostics"
            print(json.dumps({
                "cold_ms": round(cold, 1),
                "median_hot_ms": round(median(hot), 1),
                "median_stop_ms": round(median(stops), 2),
                "median_after_stop_ms": round(median(recover), 1),
                "max_after_stop_ms": round(max(recover), 1),
                "worker_loads": sum(b"ready_ms=" in line for line in lines),
                "cancelled_drained": sum(b"drained=true" in line for line in lines),
                "cancelled_reset": sum(b"drained=false" in line for line in lines),
            }), flush=True)
        finally:
            if app.returncode is None:
                app.kill()
                await app.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--python", default=os.getenv("RT_PIPER_PYTHON"))
    parser.add_argument("--model", default=os.getenv("RT_PIPER_MODEL"))
    parser.add_argument("--rounds", type=int, choices=range(1, 21), default=4)
    args = parser.parse_args()
    if not args.python or not args.model:
        parser.error("Specify --python and --model or set RT_PIPER_PYTHON and RT_PIPER_MODEL")
    asyncio.run(asyncio.wait_for(run(args), 30 + 5 * args.rounds))
