"""Live planner smoke. Uses one billable Chat Completion and synthetic text only.

Set RT_CHAT_BASE_URL, RT_CHAT_MODEL and optionally RT_CHAT_API_KEY. This test
requires no desktop permissions or voice providers. The process uses an empty
disposable history and task store. An exact launch must end with the host's
local preview result. Unexpected actions or follow-up requests fail.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import tempfile

import websockets

COMMAND = "Use the open_app tool to launch the calculator."
PREVIEW = "Preview only. No desktop changes."


async def probe(binary, home):
    env = {key: os.environ[key] for key in ("PATH", "RT_CHAT_BASE_URL", "RT_CHAT_MODEL")}
    if os.environ.get("RT_CHAT_API_KEY"):
        env["RT_CHAT_API_KEY"] = os.environ["RT_CHAT_API_KEY"]
    if "RT_PRIME_TEAM_ID" in os.environ:
        env["RT_PRIME_TEAM_ID"] = os.environ["RT_PRIME_TEAM_ID"]
    env.update(HOME=home, RT_STATE_DIR=str(Path(home)/"state"))
    proc = await asyncio.create_subprocess_exec(
        binary, "--launcher", env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        url = (await asyncio.wait_for(proc.stdout.readline(), 10)).decode().strip()
        origin, _, token = url.partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and token
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
            await ws.send(json.dumps(dict(type="auth", token=token)))
            info = json.loads(await ws.recv())
            assert info["agent"] and not info["live"] and not info["voice"]
            await ws.send(json.dumps(dict(type="text", text=COMMAND, final=True)))
            requests, events = 0, []
            final = False
            running = None
            while True:
                message = json.loads(await asyncio.wait_for(ws.recv(), 30))
                assert message["type"] != "error", message.get("message")
                if message.get("label") == "Model start":
                    requests += 1
                    assert requests == 1, "Unexpected follow-up for a single launch"
                if message["type"] == "action":
                    assert requests == 1 and len(events) < 2
                    assert message["action"] == {"kind":"open_app","app":"calculator"}
                    assert not message["early"]
                    if not events:
                        assert message["status"] == "running" and type(message["id"]) is int
                        running = message["id"]
                    else:
                        assert message["status"] == "done" and message["id"] == running
                        assert message["detail"] == PREVIEW
                    events.append(message["status"])
                if message["type"] == "reply":
                    assert not final and events == ["running", "done"] and message["text"] == PREVIEW
                    final = message["final"]
                if message["type"] == "state" and message["state"] == "idle" and final:
                    break
            assert events == ["running", "done"] and requests == 1, (events, requests)
            print(json.dumps({"model": info["model"], "requests": requests,
                              "preview": True, "open_app": "calculator", "final_reply": True}))
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    with tempfile.TemporaryDirectory() as directory:
        asyncio.run(probe(parser.parse_args().binary, directory))
