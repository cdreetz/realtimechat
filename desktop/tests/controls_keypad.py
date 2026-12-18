"""Real release helper and AT-SPI keypad. Run via sh tests/controls-keypad.sh only."""
import asyncio
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import websockets

from controls import Editor, Planner, Session, tool


AMBIGUOUS = "More than one control matched. Be more specific."
SUCCESS = "Activated a button in Editor"


class Keypad(Editor):
    """Use a real allowlisted process, never a WM_CLASS-only substitute."""

    def presses(self):
        lines = (Path.home() / "keypad.log").read_text().splitlines()
        assert int(lines[0]) == self.process.pid
        return lines[1:]

    async def start(self):
        self.process = await asyncio.create_subprocess_exec(
            "/usr/bin/gedit", "--standalone", stdin=subprocess.DEVNULL)
        for _ in range(120):
            assert self.process.returncode is None, "Gedit exited during fixture startup"
            if (Path.home() / "keypad.log").exists():
                active = subprocess.run(["xdotool", "getactivewindow", "getwindowpid"],
                                        capture_output=True, text=True, timeout=2)
                if active.returncode == 0 and active.stdout.strip() == str(self.process.pid):
                    assert self.presses() == []
                    return
            await asyncio.sleep(0.05)
        raise AssertionError("Private Gedit keypad did not load or own the active window")

    async def confirm(self, expected):
        for _ in range(60):
            if self.presses() == expected:
                return
            await asyncio.sleep(0.02)
        raise AssertionError("Wrong GTK button activation count or target")


class PagePlanner(Planner):
    def respond(self, body):
        self.request_count += 1
        assert "cobalt" not in json.dumps(body).lower(), "late label disclosed to planner"
        messages = body["messages"]
        if self.request_count == 1:
            assert messages[-1]["content"] == "Inspect the editor controls."
            return "", tool("inspect_ui", app="editor")
        assert self.request_count == 2, "unexpected request to the fixture planner"
        result, = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
        assert result["ok"]
        detail = json.loads(result["detail"])
        assert detail["app"] == "editor"
        self.controls = detail["controls"]
        assert len(self.controls) == 24
        assert len({c["handle"] for c in self.controls}) == 24
        assert sum(c["label"] == "Amber" and c["role"] == "button" for c in self.controls) == 1
        assert any(c["label"].startswith("Keypad ") for c in self.controls)
        return "Inspection complete.", None


async def inspect_page(ui):
    await ui.send(type="text", text="Inspect the editor controls.", final=True)
    first = await ui.wait("action")
    assert first["status"] == "approval"
    assert first["action"] == {"kind": "inspect_ui", "app": "editor"}
    assert ui.planner.request_count == 1
    await ui.send(type="approve", id=first["id"], allow=True)
    done = await ui.wait("action", status="done", id=first["id"])
    assert done["detail"] == "Found 24 supported controls."
    await ui.wait("reply", final=True)
    assert ui.actions() == ["approval", "running", "done"]
    assert ui.planner.request_count == 2 and len(ui.planner.controls) == 24
    assert not re.search(r"Amber|Cobalt|Keypad ", json.dumps(ui.events), re.I)
    assert ui.editor.presses() == []


async def named(ui, label, before, duplicate=False):
    ui.events.clear()
    command = f"Press the {label} button in Editor"
    await ui.send(type="text", text=command, final=True)
    first = await ui.wait("action")
    assert first["action"] == {"kind": "activate_control", "app": "editor"}
    assert first["early"] is False and ui.planner.request_count == 2
    assert ui.editor.presses() == before
    ident = first["id"]
    if duplicate:
        assert first["status"] == "failed" and first["detail"] == AMBIGUOUS
    else:
        assert first["status"] == "approval"
        assert first["detail"] == f"Editor · button “{label}”"
        await ui.send(type="approve", id=ident, allow=True)
        done = await ui.wait("action", status="done", id=ident)
        assert done["detail"] == SUCCESS
        await ui.editor.confirm(before + [label])
    reply = await ui.wait("reply", final=True)
    assert reply["text"] == (AMBIGUOUS if duplicate else SUCCESS)
    await ui.replay(ident)
    assert ui.actions() == (["failed"] if duplicate else ["approval", "running", "done"])
    assert ui.editor.presses() == (before if duplicate else before + [label])
    assert ui.planner.request_count == 2, "local lookup invoked the planner"
    for event in ui.events:
        public = dict(event)
        if event["type"] == "transcript":
            assert public.pop("text") == command
        elif event is first and not duplicate:
            del public["detail"]
        assert not re.search(r"Amber|Cobalt|Keypad |press_named_control", json.dumps(public), re.I)


async def run(binary):
    planner, editor = PagePlanner(), Keypad()
    async with await asyncio.start_server(planner.serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = dict(os.environ, RT_CHAT_BASE_URL=f"http://127.0.0.1:{port}/v1")
        helper = await asyncio.create_subprocess_exec(
            binary, "--launcher", "--live", env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            link = await asyncio.wait_for(helper.stdout.readline(), 5)
            origin, _, token = link.decode().strip().partition("/#token=")
            assert re.fullmatch(r"http://127\.0\.0\.1:\d+", origin) and token
            await editor.start()
            async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
                ui = Session(ws, planner, editor)
                await ui.send(type="auth", token=token)
                await ui.wait("ready", live=True, agent=True)
                await inspect_page(ui)
                await named(ui, "Cobalt", [])
                await named(ui, "Amber", ["Cobalt"], duplicate=True)
                # A fresh scan and an independent click close the ordering
                # barrier after both obsolete approvals, without a grace sleep.
                await named(ui, "Keypad 12", ["Cobalt"])
                assert editor.presses() == ["Cobalt", "Keypad 12"]
            helper.stdin.close()
            assert await asyncio.wait_for(helper.wait(), 5) == 0
        finally:
            if helper.returncode is None:
                helper.kill()
                await helper.wait()
            await editor.close()
            if planner.failure:
                raise planner.failure


if __name__ == "__main__":
    if not __debug__ or os.environ.get("RT_TEST_KEYPAD") != "1" or len(sys.argv) > 2:
        sys.exit("Use sh tests/controls-keypad.sh [path/to/realtime-desktop] with assertions enabled.")
    path = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
    asyncio.run(asyncio.wait_for(run(path), 30))
    print("GTK keypad passed planner cap, late named press, late duplicate rejection and replay")
