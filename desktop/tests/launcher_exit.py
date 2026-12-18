"""Exercise real preview helper termination without closing its active controller."""
import asyncio
from collections import Counter
from contextlib import suppress
import json
from pathlib import Path
import signal
import statistics
import sys
import tempfile
import time
from urllib.parse import urlsplit

import websockets

from recovery import Provider, host


async def until(panel, kind, **fields):
    while True:
        item = await panel.receive()
        if item["type"] == kind and fields.items() <= item.items():
            return item


async def closed(ws):
    # Stale controller must not dispatch after suspension, even while the
    # other peer is still waiting to authenticate.
    with suppress(websockets.exceptions.ConnectionClosed):
        while True:
            event = json.loads(await ws.recv())
            assert event["type"] not in ("ready", "reply", "heartbeat"), event["type"]
            assert event["type"] != "action" or event["status"] == "cancelled"


async def measure_shutdown(panel, idle, interrupt, release_on_disconnect=None):
    start = time.perf_counter_ns()
    if interrupt:
        panel.proc.send_signal(signal.SIGINT)
    else:
        panel.proc.stdin.close()
    await asyncio.gather(closed(panel.ws), closed(idle))
    disconnected = (time.perf_counter_ns() - start) / 1e6
    # Both controller sockets closed on revocation. Let a draft arrive in
    # the HTTP drain window, while the partial request still pins the server.
    # A late success must not launch a new review or replace the durable task.
    if release_on_disconnect is not None:
        release_on_disconnect.set()
    assert await panel.proc.wait() == 0
    return disconnected, (time.perf_counter_ns() - start) / 1e6


async def cycle(binary, provider, mode, interrupt, late_draft=False):
    name = "Unfinished task"
    busy, release = provider.hold(name)
    chat, resume = asyncio.Event(), asyncio.Event()
    provider.foreground_gate = (chat, resume)
    async with host(binary, provider) as panel:
        await panel.command("submit", name, "running")
        await asyncio.wait_for(busy.wait(), 3)
        port = urlsplit(panel.origin).port
        url = panel.origin.replace("http:", "ws:") + "/ws"
        async with websockets.connect(url, origin=panel.origin) as idle:
            # Keep a partial request alive through shutdown. In Stop mode,
            # also deliberately withhold the authenticated Stop receipt.
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            try:
                if mode == "stop":
                    writer.write((f"POST /stop HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                                  f"Authorization: Bearer {panel.token}\r\n"
                                  "Content-Length: 0\r\nConnection: close\r\n\r\n").encode())
                    await writer.drain()
                    await until(panel, "native_stop")
                else:
                    writer.write(b"GET / HTTP/1.1\r\n")
                    await writer.drain()
                    if mode == "approval":
                        await panel.send(type="text", text="Type in notes hello", final=True)
                        await until(panel, "action", status="approval")
                    else:
                        await panel.send(type="text", text="What is foreground-only?", final=True)
                        await asyncio.wait_for(chat.wait(), 3)
                # AppKit sends SIGTERM at 1.5 seconds. No signal or ACK from
                # this harness should be needed to get a clean exit.
                elapsed = await asyncio.wait_for(measure_shutdown(
                    panel, idle, interrupt, release if late_draft else None), 1.5)
                with suppress(ConnectionError):
                    assert b" 204 " not in await asyncio.wait_for(reader.read(), 1)
            finally:
                writer.close()
                release.set()
                resume.set()

    saved = provider.persisted()[name]["status"]
    assert saved == "running", (mode, interrupt, late_draft, saved, provider.calls)
    async with host(binary, provider) as next_panel:
        assert next_panel.token != panel.token
        # host() already consumed the initial snapshot. No event will
        # repair a wrong terminal status, so report the actual state now.
        resumed = next_panel.items.get(name, {}).get("status")
        assert resumed == "interrupted", (mode, interrupt, late_draft, resumed)
        assert provider.calls == Counter({(name, 1): 1}), "unrequested task replay"
        await next_panel.send(type="text", text="Open Calculator", final=True)
        done = await until(next_panel, "action", status="done")
        assert done["action"] == {"kind": "open_app", "app": "calculator"}
        await until(next_panel, "reply", final=True)
    if provider.failure:
        raise provider.failure
    return elapsed


async def main(binary):
    for interrupt in (False, True):
        values = []
        for mode in ("approval", "stop", "planner"):
            for sample in range(4):
                with tempfile.TemporaryDirectory() as folder:
                    provider = Provider(Path(folder) / "tasks")
                    async with await asyncio.start_server(provider.serve, "127.0.0.1", 0) as server:
                        provider.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
                        values.append(await cycle(binary, provider, mode, interrupt, sample % 2 == 1))
        closed_ms, exits_ms = zip(*values)
        print("SIGINT" if interrupt else "Launcher EOF", "clean exits", len(values),
              "both sockets closed median ms", round(statistics.median(closed_ms), 3),
              "exit median ms", round(statistics.median(exits_ms), 3),
              "max ms", round(max(exits_ms), 3))
    print("24 fresh controllers, interrupted drafts and zero duplicate worker calls")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this test")
    target = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
    asyncio.run(asyncio.wait_for(main(target), timeout=60))
