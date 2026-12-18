"""Stress cancellation over real loopback transports with no live host or keys."""
import asyncio
import json
import math
import os
import statistics
import sys
import tempfile
import time
from urllib.parse import urlsplit

import websockets


async def main(binary, home):
    pending = asyncio.Queue()

    async def delayed_planner(reader, writer):
        try:
            headers = await reader.readuntil(b"\r\n\r\n")
            length = next(int(h.split(b":")[1]) for h in headers.splitlines()
                          if h.lower().startswith(b"content-length:"))
            body = json.loads(await reader.readexactly(length))
            assert body["stream"] and body["tools"]
            release = asyncio.Event()
            await pending.put(release)
            await release.wait()
            # Try to finish a formerly valid tool call after cancellation.
            call = dict(index=0, function=dict(name="open_app", arguments='{"app":"terminal"}'))
            packet = {"choices": [{"delta": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]}
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
            writer.write(("data: " + json.dumps(packet) + "\n\ndata: [DONE]\n\n").encode())
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    fake = await asyncio.start_server(delayed_planner, "127.0.0.1", 0)
    endpoint = f"http://127.0.0.1:{fake.sockets[0].getsockname()[1]}/v1"
    app = await asyncio.create_subprocess_exec(binary, "--launcher", env={
        "PATH": os.environ["PATH"], "HOME": home, "RT_CHAT_BASE_URL": endpoint,
    }, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    samples = {"native": [], "panel": [], "acknowledged": []}
    try:
        url = (await app.stdout.readline()).decode().strip()
        origin, _, key = url.partition("/#token=")
        port = urlsplit(origin).port
        assert port and key
        async with websockets.connect(origin.replace("http:", "ws:")+"/ws", origin=origin) as ws:
            async def send(**event):
                await ws.send(json.dumps(event))

            async def until(kind, **expect):
                while True:
                    item = json.loads(await ws.recv())
                    assert item["type"] != "error", item
                    if item["type"] == "action":
                        assert item["action"].get("app") != "terminal", "stale model action"
                        if item["action"].get("kind") == "type_text":
                            assert item["status"] in ("approval", "cancelled"), "stale approval"
                    if item["type"] == kind and expect.items() <= item.items():
                        return item

            async def stop(mode):
                started = time.perf_counter_ns()
                if mode == "panel":
                    await send(type="stop")
                else:
                    reader, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.write((f"POST /stop HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                                  f"Authorization: Bearer {key}\r\nContent-Length: 0\r\n"
                                  "Connection: close\r\n\r\n").encode())
                    await writer.drain()
                    barrier = await until("native_stop")
                    await send(type="text", text="Open Terminal", final=True)
                    await send(type="ack_stop", id=barrier["id"])
                await until("clear_audio")
                samples[mode].append((time.perf_counter_ns()-started)/1e6)
                if mode == "native":
                    assert b" 204 " in await reader.readline()
                    samples["acknowledged"].append((time.perf_counter_ns()-started)/1e6)
                    writer.close()
                    await writer.wait_closed()
                await until("state", state="idle")

            await send(type="auth", token=key)
            await until("ready", live=False, agent=True)
            for i in range(250):
                mode = "native" if i % 2 else "panel"
                await send(type="text", text=f"Use your tools on task number {i}", final=True)
                await until("metric", label="Model start")
                release = await pending.get()
                await stop(mode)
                release.set()
                await send(type="text", text=f"Type in notes message {i}", final=True)
                prompt = await until("action", status="approval")
                await stop(mode)
                await send(type="approve", allow=True, id=prompt["id"])
                await send(type="text", text="Open calculator", final=True)
                done = await until("action", status="done")
                assert done["action"] == {"kind": "open_app", "app": "calculator"}
                await until("reply", final=True)
            app.stdin.close()
            assert await asyncio.wait_for(app.wait(), 5) == 0
    finally:
        fake.close()
        await fake.wait_closed()
        if app.returncode is None:
            app.kill()
            await app.wait()
    for mode, values in samples.items():
        label = "native stop through clear_audio and HTTP 204" if mode == "acknowledged" else mode + " stop to clear_audio"
        print(label, "ms", "n", len(values),
              "median", round(statistics.median(values), 3),
              "p95", round(sorted(values)[math.ceil(.95*len(values))-1], 3),
              "max", round(max(values), 3))
    print("No stale model or approval actions observed across 500 interruptions")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        target = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
        asyncio.run(asyncio.wait_for(main(target, folder), 60))
