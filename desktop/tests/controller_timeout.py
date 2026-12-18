"""Pause only an isolated preview helper with a pending approval in its socket.

Run on a disposable Linux host. Never stop the desktop that runs the tests.
"""
import asyncio
import json
import os
import signal
import sys
import tempfile
import time

import websockets

from launcher_exit import closed, until
from recovery import Panel


async def run(binary, home):
    process = await asyncio.create_subprocess_exec(
        binary, "--launcher", env={"HOME": home, "PATH": os.environ["PATH"]},
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        url = (await asyncio.wait_for(process.stdout.readline(), 5)).decode().strip()
        origin, sep, token = url.partition("/#token=")
        assert sep and token and origin.startswith("http://127.0.0.1:")

        def connect():
            return websockets.connect("ws" + origin[4:] + "/ws", origin=origin, close_timeout=1)

        async def auth(ws):
            await ws.send(json.dumps({"type": "auth", "token": token}))
            ready = json.loads(await ws.recv())
            assert ready["type"] == "ready" and ready["heartbeat"] and ready["live"] is False

        class Fixture:
            failure = None

        async with connect() as stalled:
            await auth(stalled)
            panel = Panel(stalled, process, Fixture())
            await panel.send(type="heartbeat", id=1)
            await until(panel, "heartbeat", id=1)
            await panel.send(type="text", text="Type in notes paused draft", final=True)
            prompt = await until(panel, "action", status="approval")
            process.send_signal(signal.SIGSTOP)
            try:
                _, status = await asyncio.to_thread(os.waitpid, process.pid, os.WUNTRACED)
                assert os.WIFSTOPPED(status)
                # Send a renewal and an approval while the helper cannot read.
                # Neither may resurrect the lease once six seconds have elapsed.
                await panel.send(type="heartbeat", id=2)
                await panel.send(type="approve", id=prompt["id"], allow=True)
                await panel.send(type="text", text="Open Terminal", final=True)
                await asyncio.sleep(6.2)
            finally:
                start = time.perf_counter()
                process.send_signal(signal.SIGCONT)
            await asyncio.wait_for(closed(stalled), 1.0)
            stale_ms = 1000 * (time.perf_counter() - start)
        async with connect() as fresh:
            await auth(fresh)
            next_panel = Panel(fresh, process, Fixture())
            await next_panel.send(type="heartbeat", id=1)
            await until(next_panel, "heartbeat", id=1)
            await next_panel.send(type="text", text="Open Calculator", final=True)
            done = await until(next_panel, "action", status="done")
            assert done["action"] == {"kind": "open_app", "app": "calculator"}
            await until(next_panel, "reply", final=True)
        process.stdin.close()
        assert await asyncio.wait_for(process.wait(), 2) == 0
        print("Stopped helper rejected buffered renewal, approval and command after 6.2 s.",
              "Socket closed in", round(stale_ms, 3), "ms after resume. Fresh preview passed.")
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this test")
    with tempfile.TemporaryDirectory() as directory:
        target = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
        asyncio.run(asyncio.wait_for(run(target, directory), 20))
