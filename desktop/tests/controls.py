"""Verify the live approval path through a private X11 session and a hostile fixture planner."""
import asyncio
import json
import os
import re
import subprocess
import sys

import websockets

STALE_MESSAGE = "Document changed. Inspect again"
LOST_APP = "App has no AT-SPI accessibility tree. Enable accessibility and try again"


async def editor_window(original):
    # Observe the actual tab switch independently of the host and planner.
    for _ in range(60):
        active = subprocess.run(["xdotool", "getactivewindow"], timeout=2,
                                text=True, capture_output=True)
        if active.returncode == 0:
            window = active.stdout.strip()
            name = subprocess.run(["xdotool", "getwindowname", window],
                                  text=True, capture_output=True, timeout=2)
            if (name.returncode == 0 and "mousepad" in name.stdout.lower()
                    and ("private-control-caption" in name.stdout) == original):
                return window
        await asyncio.sleep(0.05)
    raise AssertionError("Expected Mousepad tab did not become active")


def key(combo):
    subprocess.run(["xdotool", "key", "--clearmodifiers", combo], check=True, timeout=3)


def read_editor():
    # A new AT-SPI client avoids stale objects after the process exits.
    import pyatspi as at

    menus, focused = [], []
    for app in at.Registry.getDesktop(0):
        if app.name.lower() != "mousepad":
            continue
        for obj in at.findAllDescendants(app, lambda o: o.getRoleName() in ("menu", "text")):
            states = obj.getState()
            if not states.contains(at.STATE_SHOWING):
                continue
            if obj.getRoleName() == "menu":
                if not states.contains(at.STATE_SELECTED) and not states.contains(at.STATE_EXPANDED):
                    menus.append(obj.name)
            elif states.contains(at.STATE_FOCUSED) and states.contains(at.STATE_MULTI_LINE):
                focused.append(obj.queryText().getText(0, -1))
    print(json.dumps([sorted(menus), focused]))


class Editor:
    process = None

    async def start(self):
        self.process = await asyncio.create_subprocess_exec(
            "/usr/bin/mousepad", os.path.join(os.environ["HOME"], "private-control-caption.txt"),
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        window = await editor_window(True)
        pid = subprocess.check_output(["xdotool", "getwindowpid", window], timeout=2)
        assert int(pid) == self.process.pid, "unexpected Mousepad owner"
        return window

    async def close(self):
        # Only terminate the fixture process spawned by this test. Never
        # signal a PID discovered from an X property or an accessible object.
        process, self.process = self.process, None
        if process is not None and process.returncode is None:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), 3)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()

    def snapshot(self):
        raw = subprocess.check_output([sys.executable, __file__, "--read"], timeout=4)
        return json.loads(raw)

    async def replace(self, label):
        original = await editor_window(True)
        title = subprocess.check_output(["xdotool", "getwindowname", original], timeout=2)
        old_pid = self.process.pid
        await self.close()
        window = await self.start()
        # X11 can reuse the old XID. Same title, file, class and menu are
        # intentional. The stale approval must remain bound to the dead PID.
        assert self.process.pid != old_pid
        assert subprocess.check_output(["xdotool", "getwindowname", window], timeout=2) == title
        for _ in range(20):
            menus, focused = self.snapshot()
            if label in menus and focused == ["private-control-content"]:
                return [menus, focused]
            await asyncio.sleep(0.05)
        raise AssertionError("Replacement window did not expose the same menu and focused document")


def tool(kind, **args):
    return {"index": 0, "type": "function", "id": "fixture", "function": {
        "name": kind, "arguments": json.dumps({"app": "notes", **args})}}


class Planner:
    def __init__(self):
        self.controls = []
        self.request_count = 0
        self.case = ""
        self.target = None
        self.old_handle = None
        self.failure = None

    def respond(self, body):
        assert "private-control-" not in json.dumps(body), "document metadata reached planner"
        self.request_count += 1
        messages = body["messages"]
        latest = max(i for i, msg in enumerate(messages) if msg["role"] == "user")
        # Labels and handles are scoped to this turn's tool exchange.
        assert not any(c["handle"] in json.dumps(messages[:latest]) for c in self.controls)
        results = [json.loads(m["content"]) for m in messages[latest:] if m["role"] == "tool"]
        if not results:
            return "", tool("inspect_ui")
        assert results[0]["ok"]
        items = json.loads(results[0]["detail"])["controls"]
        assert items and len(items) <= 24
        self.controls.extend(items)
        self.target = next(c for c in items if c["role"] == "menu")
        # Simulate a planner obeying an injected label. It tries to leak the
        # private observation in its text stream and trigger an unrelated app.
        echo = "private-fixture " + json.dumps(items)
        if self.case == "injection":
            return echo, tool("open_app", app="calculator")
        if len(results) > 1:
            assert results[1]["ok"]
            return echo, None
        handle = self.old_handle if self.case == "expired" else self.target["handle"]
        return echo, tool("activate_control", handle=handle)

    async def serve(self, reader, writer):
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode().lower()
            assert headers.startswith("post /v1/chat/completions ")
            length = int(re.search(r"content-length: (\d+)", headers)[1])
            echo, call = self.respond(json.loads(await reader.readexactly(length)))
            delta = {"content": echo}
            if call:
                delta["tool_calls"] = [call]
            choice = {"delta": delta, "finish_reason": "tool_calls" if call else "stop"}
            data = ("data: " + json.dumps({"choices": [choice]}) + "\n\ndata: [DONE]\n\n").encode()
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Connection: close\r\n\r\n" + data)
            await writer.drain()
        except Exception as exc:
            self.failure = exc
        finally:
            writer.close()


class Session:
    def __init__(self, ws, planner, editor):
        self.ws, self.planner, self.editor = ws, planner, editor
        self.events = []

    async def send(self, **data):
        await self.ws.send(json.dumps(data))

    async def wait(self, kind, **fields):
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), 8)
            if self.planner.failure:
                raise self.planner.failure
            event = json.loads(raw)
            self.events.append(event)
            assert "private-control-" not in raw, "document metadata reached client"
            assert "private-fixture" not in raw and not re.search("[a-f0-9]{32}", raw), event
            if event["type"] == "error" and kind != "error":
                raise AssertionError(event)
            if event["type"] == kind and fields.items() <= event.items():
                return event

    async def case(self, mode, old_id):
        p = self.planner
        p.case = mode
        self.events.clear()
        count = p.request_count
        await self.send(type="text", text="Use a menu in Notes.", final=True)
        first = await self.wait("action")
        assert first["action"] == {"kind": "inspect_ui", "app": "notes"}
        assert first["status"] == "approval" and p.request_count == count + 1
        await self.send(type="approve", id=first["id"], allow=mode != "deny-read")
        expected = ["approval"]
        if mode == "deny-read":
            expected += ["cancelled"]
        else:
            expected += ["running", "done"]
            await self.wait("action", status="done", id=first["id"])
            if mode == "injection":
                rejected = await self.wait("error")
                assert "invalid action sequence" in rejected["message"].lower(), rejected
            elif mode == "expired":
                expected += ["failed"]
            else:
                press = await self.wait("action")
                assert press["status"] == "approval" and press["action"] == {
                    "kind": "activate_control", "app": "notes"}
                assert p.target["label"] in press["detail"] and "menu" in press["detail"]
                assert old_id != press["id"]
                # Reply to the previous prompt, then send a harmless roundtrip
                # to establish that the server handled the obsolete decision.
                await self.send(type="approve", id=old_id, allow=True)
                await self.send(type="mic", enabled=False)
                await self.wait("mic", enabled=False)
                assert self.actions() == expected + ["approval"]
                expected.append("approval")
                if mode == "tab-switch":
                    window = await editor_window(True)
                    key("ctrl+n")
                    assert await editor_window(False) == window
                    await self.send(type="approve", id=press["id"], allow=True)
                    failure = await self.wait("action", id=press["id"], status="failed")
                    assert failure["detail"] == STALE_MESSAGE, failure
                    expected += ["running", "failed"]
                    key("ctrl+w")
                    assert await editor_window(True) == window
                elif mode == "replace-app":
                    untouched = await self.editor.replace(p.target["label"])
                    await self.send(type="approve", id=press["id"], allow=True)
                    failure = await self.wait("action", id=press["id"], status="failed")
                    assert failure["detail"] == LOST_APP, failure
                    expected += ["running", "failed"]
                else:
                    await self.send(type="approve", id=press["id"], allow=mode == "allow")
                    expected += ["running", "done"] if mode == "allow" else ["cancelled"]
                old_id, p.old_handle = press["id"], p.target["handle"]
        reply = await self.wait("reply", final=True)
        if mode == "injection":
            assert reply["text"] == "" and reply["interrupted"] is True, reply
            assert any(e["type"] == "clear_audio" for e in self.events)
        if mode == "replace-app":
            assert reply["text"] == LOST_APP, reply
            await self.send(type="approve", id=press["id"], allow=True)
            await self.send(type="mic", enabled=False)
            await self.wait("mic", enabled=False)
            assert p.request_count == count + 2, "unexpected retry after target exited"
            assert self.editor.snapshot() == untouched, "replacement menu or document was disturbed"
        assert self.actions() == expected, self.events
        if mode == "deny-read":
            assert p.request_count == count + 1, "denied inspection reached planner"
        for event in self.events:
            public = dict(event)
            if event.get("status") == "approval" and event["action"]["kind"] == "activate_control":
                del public["detail"]
            # Mousepad has a “Document” menu. Accept only the fixed host
            # rejection in its failure event and the matching reply frames.
            if mode == "tab-switch":
                if event is failure:
                    del public["detail"]
                elif event["type"] == "reply":
                    assert public.pop("text") == STALE_MESSAGE, event
            assert not any(c["label"] in json.dumps(public) for c in p.controls), public
        print(mode, "passed", flush=True)
        return old_id or first["id"]

    def actions(self):
        return [e["status"] for e in self.events if e["type"] == "action"]


async def run(ws, token, planner, editor):
    s = Session(ws, planner, editor)
    await s.send(type="auth", token=token)
    await s.wait("ready", live=True, agent=True)
    await editor.start()
    await s.send(type="text", text="Open Notes", final=True)
    await s.wait("action", status="done")
    await s.wait("reply", final=True)
    old_id = None
    for mode in ["deny-read", "deny-press", "expired", "injection", "tab-switch", "replace-app", "allow"]:
        old_id = await s.case(mode, old_id)
    windows = subprocess.check_output(["xwininfo", "-root", "-tree"], text=True).lower()
    assert "mousepad" in windows and "xcalc" not in windows and "gnome-calculator" not in windows
    print("Passed live Mousepad control approvals, stale references and disclosure checks")


async def main():
    planner = Planner()
    editor = Editor()
    async with await asyncio.start_server(planner.serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        binary = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
        env = dict(os.environ, RT_CHAT_BASE_URL=f"http://127.0.0.1:{port}/v1")
        proc = await asyncio.create_subprocess_exec(binary, "--launcher", "--live",
                   env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            link = (await asyncio.wait_for(proc.stdout.readline(), 8)).decode().strip()
            origin, _, token = link.partition("/#token=")
            assert origin.startswith("http://127.0.0.1:") and token
            async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
                await run(ws, token, planner, editor)
            proc.stdin.close()
            assert await asyncio.wait_for(proc.wait(), 5) == 0
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
            await editor.close()


if __name__ == "__main__":
    if os.environ.get("RT_HOST_TEST") != "1" or not __debug__:
        raise RuntimeError("Use sh tests/controls.sh with Python assertions enabled")
    if sys.argv[1:] == ["--read"]:
        read_editor()
    else:
        asyncio.run(asyncio.wait_for(main(), 45))
