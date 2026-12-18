"""Validate one-shot document binding through the live app in isolated Xvfb."""
import asyncio
import json
import os
import subprocess
import sys

import websockets

SEED = "only-visible-in-the-editor"


def read_document():
    # Fresh client for each probe to avoid cached GTK tab visibility.
    import pyatspi as at

    matches = []
    for app in at.Registry.getDesktop(0):
        if app.name.lower() != "mousepad":
            continue
        for item in at.findAllDescendants(app, lambda obj: obj.getRoleName() == "text"):
            states = item.getState()
            if all(states.contains(state) for state in
                   (at.STATE_SHOWING, at.STATE_EDITABLE, at.STATE_MULTI_LINE, at.STATE_FOCUSED)):
                text = item.queryText()
                matches.append([text.getText(0, -1), text.caretOffset])
    print(json.dumps(matches))


async def expect_document(value, caret=None):
    for _ in range(20):
        raw = subprocess.check_output([sys.executable, __file__, "--read"], timeout=4)
        entries = json.loads(raw)
        if len(entries) == 1 and entries[0][0] == value and (caret is None or entries[0][1] == caret):
            return
        await asyncio.sleep(0.04)
    raise AssertionError(f"Wrong Mousepad text or caret: {entries!r}")


def key(combo):
    subprocess.run(["xdotool", "key", "--clearmodifiers", combo], check=True, timeout=3)


async def check(ws, token):
    statuses = {}

    async def send(**payload):
        await ws.send(json.dumps(payload))

    async def wait(kind, **expected):
        while True:
            raw = await asyncio.wait_for(ws.recv(), 6)
            assert SEED not in raw and "private-fixture-839" not in raw, "document data leaked"
            item = json.loads(raw)
            assert item["type"] != "error", item
            if item["type"] == "action":
                statuses.setdefault(item["id"], []).append(item["status"])
            if item["type"] == kind and expected.items() <= item.items():
                return item

    async def propose(text):
        await send(type="text", text="Type in Notes: " + text, final=True)
        event = await wait("action", status="approval")
        assert event["action"] == {"kind": "type_text", "app": "notes", "text": text}
        return event["id"]

    async def approve(op, outcome):
        await send(type="approve", id=op, allow=True)
        await wait("reply", final=True)
        actions = statuses.pop(op)
        assert actions[-1] == outcome, actions

    await send(type="auth", token=token)
    await wait("ready", live=True)
    await expect_document(SEED)
    key("ctrl+Home")
    await expect_document(SEED, 0)

    op = await propose("never insert after a document switch")
    key("ctrl+n")
    await expect_document("", 0)
    await approve(op, "failed")
    await expect_document("", 0)
    key("ctrl+w")
    await expect_document(SEED, 0)

    op = await propose("never insert after a caret move")
    key("ctrl+End")
    await expect_document(SEED, len(SEED))
    await approve(op, "failed")
    await expect_document(SEED, len(SEED))

    payload = "verified 👋"
    op = await propose(payload)
    await approve(op, "done")
    await expect_document(SEED + payload)
    # A second reply to the same prompt cannot insert again.
    await send(type="approve", id=op, allow=True)
    await send(type="mic", enabled=False)
    await wait("mic", enabled=False)
    await expect_document(SEED + payload)
    assert not statuses, statuses
    print("Passed real document switch, caret change, private readback and approval replay")


async def main():
    binary = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
    proc = await asyncio.create_subprocess_exec(binary, "--launcher", "--live",
              stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        link = (await asyncio.wait_for(proc.stdout.readline(), 10)).decode().strip()
        origin, _, token = link.partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and token
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
            await check(ws, token)
        proc.stdin.close()
        assert await asyncio.wait_for(proc.wait(), 5) == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


if __name__ == "__main__":
    if os.environ.get("RT_INSERT_TEST") != "1" or not __debug__:
        raise RuntimeError("Use sh tests/insert.sh with Python assertions enabled")
    if sys.argv[1:] == ["--read"]:
        read_document()
    else:
        asyncio.run(asyncio.wait_for(main(), 45))
