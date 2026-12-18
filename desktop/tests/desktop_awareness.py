"""Preview desktop questions and API configuration. No live host, mic or cloud calls.

From desktop/ run python3 tests/desktop_awareness.py [path/to/realtime-desktop].
"""
import asyncio
from contextlib import asynccontextmanager
from email.parser import BytesHeaderParser
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile

import websockets


HELP = "What can you help me with?"
DESKTOP = "Can you see my desktop?"
DESCRIBE = {"kind": "describe_desktop"}
PREVIEW = "Preview only. No desktop changes."
DUMMY = "sk-synthetic-handshake-only"
STALE = "No. Stale answer from a different question."


class Panel:
    def __init__(self, ws, *, mac_bundle=False):
        self.ws = ws
        self.mac_bundle = mac_bundle
        self.ids = set()
        self.serial = 0
        self.allowed_preview = []

    async def send(self, **message):
        await self.ws.send(json.dumps(message))

    async def expect(self, kind, **fields):
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), 4)
            assert isinstance(raw, str) and DUMMY not in raw and STALE not in raw
            event = json.loads(raw)
            actual = event["type"]
            if actual in ("clear_audio", "state"):
                continue
            if actual == "metric" and event["label"] != "Model start":
                continue
            if actual == "tasks":
                assert event["items"] == []
                continue
            if actual == "preview":
                assert event["actions"] in ([], self.allowed_preview)
                continue
            assert actual == kind, f"Unexpected {actual} while waiting for {kind}"
            assert fields.items() <= event.items(), f"Unexpected {kind} details"
            return event

    async def transcript(self, text, final):
        await self.send(type="text", text=text, final=final)
        await self.expect("transcript", text=text, final=final)

    async def barrier(self):
        self.serial += 1
        await self.send(type="heartbeat", id=self.serial)
        await self.expect("heartbeat", id=self.serial)

    async def preview_actions(self, words, *expected, partials=()):
        self.allowed_preview = []
        for partial in partials:
            await self.transcript(partial, False)
            await self.barrier()
        await self.transcript(words, True)
        for action in expected:
            start = await self.expect("action", status="running", action=action, early=False)
            ident = start["id"]
            assert type(ident) is int and ident not in self.ids
            self.ids.add(ident)
            result = await self.expect("action", status="done", action=action, early=False, id=ident,
                                       detail=PREVIEW)
            assert not {"windows", "controls", "owner", "file", "path", "image", "screenshot"}.intersection(result)
        while True:
            reply = await self.expect("reply")
            if reply["final"]:
                moved = any(action["kind"] in ("snap_window", "place_window") for action in expected)
                if moved and self.mac_bundle:
                    assert reply["text"] == ("Preview only. No window moved. Open Check setup for Accessibility. "
                                             "Then choose Live control in Session settings and click Apply and restart.")
                else:
                    assert reply["text"] == PREVIEW
                break
        await self.barrier()

    async def refusal(self, words, *fragments):
        self.allowed_preview = []
        await self.transcript(words, True)
        # No preview, execution, approval, or planner round is permitted.
        answer = await self.expect("reply", final=False)
        assert all(part in answer["text"].lower() for part in fragments)
        final = await self.expect("reply", text=answer["text"], final=True)
        assert not final.get("interrupted")
        await self.barrier()

    async def question(self, text, kind, partials=()):
        action = {"kind": "list_windows"} if kind == "desktop" else DESCRIBE
        self.allowed_preview = [] if kind == "help" else [action]
        for partial in partials:
            await self.transcript(partial, False)
        await self.transcript(text, True)
        self.allowed_preview = []
        if kind != "help":
            start = await self.expect("action", status="running", action=action, early=False)
            ident = start["id"]
            assert type(ident) is int and ident not in self.ids
            self.ids.add(ident)
            done = await self.expect("action", status="done", action=action, early=False,
                                     id=ident, detail=PREVIEW)
            assert "windows" not in done
        answer = ""
        while True:
            event = await self.expect("reply")
            assert not event.get("interrupted") and event["text"].startswith(answer)
            answer = event["text"]
            if event["final"]:
                break
        if kind == "help":
            assert "Preview" in answer and "Calculator" in answer
            assert "list my windows" in answer.lower()
            if self.mac_bundle:
                assert "Launch only in Session settings" in answer
        elif kind == "desktop" and self.mac_bundle:
            assert answer == ("Preview is on. I haven’t read your desktop. Choose Launch only in Session settings, "
                              "then ask “List my windows” to see app names. Reading screen contents requires "
                              "a separate screenshot review.")
        elif kind == "desktop":
            assert answer == ("Preview is on. I haven’t read your desktop. In live control I can "
                              "list visible windows and check focus. I can’t see screen contents.")
        else:
            assert answer == PREVIEW
        await self.barrier()  # Reject duplicate actions, model dispatch or a second completion.


@asynccontextmanager
async def preview(binary, *, api=False, **config):
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"), **config)
        args = [binary, "--launcher"]
        if api:
            args.append("--api")
            env["OPENAI_API_KEY"] = DUMMY
        child = await asyncio.create_subprocess_exec(
            *args, env=env, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            line = await asyncio.wait_for(child.stdout.readline(), 8)
            match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
            assert match, "Expected private launcher URL"
            origin, token = (part.decode() for part in match.groups())
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=3, close_timeout=1) as ws:
                mac_bundle = sys.platform == "darwin" and Path(binary).resolve().parts[-3:] == (
                    "Contents", "Helpers", "realtime-desktop")
                panel = Panel(ws, mac_bundle=mac_bundle)
                await panel.send(type="auth", token=token)
                ready = await panel.expect("ready", live=False, remote=False, agent=True,
                                           voice=api, tts=api, tasks=True)
                yield panel, ready
            child.stdin.close()
            assert await asyncio.wait_for(child.wait(), 5) == 0
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()


async def speculate(panel, connections, *, private_terms=()):
    # Complete an unrelated partial before recognition revises the question.
    # Closing the HTTP connection and echoing a heartbeat avoids a timing sleep.
    partial = "Explain photosynthesis?"
    await panel.transcript(partial, False)
    await panel.expect("metric", label="Model start")
    reader, writer = await asyncio.wait_for(connections.get(), 3)
    try:
        assert await reader.readline() == b"POST /v1/chat/completions HTTP/1.1\r\n"
        headers = BytesHeaderParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
        assert "Authorization" not in headers
        request = json.loads(await reader.readexactly(int(headers["Content-Length"])))
        assert request["stream"] and request["messages"][-1] == {"role": "user", "content": partial}
        for message in request["messages"]:
            if message.get("role") != "system":
                assert not any(term in json.dumps(message).lower() for term in private_terms)
        choice = {"delta": {"content": STALE}, "finish_reason": "stop"}
        data = "data: " + json.dumps({"choices": [choice]}) + "\n\ndata: [DONE]\n\n"
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     b"Connection: close\r\n\r\n" + data.encode())
        await writer.drain()
        writer.write_eof()
        assert await asyncio.wait_for(reader.read(1), 3) == b""
    finally:
        writer.close()
        await writer.wait_closed()
    await panel.barrier()


async def private_commands(ui, connections):
    before = len(ui.ids)

    async def check_history():
        # Inspect history before its six-turn cap can evict a leak. This
        # isolated session has no earlier, public actions or file commands.
        await speculate(ui, connections, private_terms=(
            "chrome", "looking at", "read my screen", "screenshot", "desktop file",
            "my desktop", "of the desktop", "corner", "spaces", "minimize", "delete it",
            PREVIEW.lower(),
        ))
        await ui.question(HELP, "help")
        assert connections.empty()

    await ui.preview_actions("Open Chrome.", dict(kind="chrome", mode="open"),
                             partials=("Open", "Open Chrome"))
    await ui.preview_actions("Open a new Google Chrome window.", dict(kind="chrome", mode="new_window"),
                             partials=("Open a new", "Open a new Google Chrome window"))
    pair = "Open 2 new Chrome windows and put one on each side of the view."
    await ui.preview_actions(pair, dict(kind="chrome", mode="pair"),
                             partials=("Open 2 new Chrome windows", pair))
    for question in ("What am I looking at?", "Read my screen."):
        await ui.preview_actions(question, dict(kind="look", question=question),
                                 partials=(question,))
    await check_history()
    for corner, words in (
        ("top_right", "Open the file on the top right of my desktop."),
        ("top_left", "Open the desktop file in the top left."),
        ("bottom_right", "Open the file in the bottom-right corner of the desktop."),
        ("bottom_left", "Open the bottom left desktop file."),
    ):
        await ui.preview_actions(words, dict(kind="desktop_file", corner=corner), partials=(words,))

    # Unsupported or mixed commands cannot execute a subset of the request.
    await ui.refusal("Go to Mac desktop 2, min any apps that are open there, then " + pair,
                     "spaces", "minimize")
    await ui.refusal("Open Chrome and minimize all apps.", "spaces", "minimize")
    await check_history()
    await ui.refusal("Open Chrome, then open Safari.", "chrome", "side by side")
    await ui.refusal("Don't open a new Chrome window.", "chrome")
    await ui.refusal("Open three Chrome windows side by side.", "chrome")
    await ui.refusal("Open the file on the right.", "corner")
    await ui.refusal("Open the file on the top right of my desktop and delete it.", "corner")
    await ui.refusal("What am I looking at and click the button?", "screen", "screenshot")
    assert len(ui.ids) == before + 9
    await check_history()


async def main(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with socket.socket() as sock:
        # Reserve a loopback port without listening. A fallback to chat cannot
        # answer even accidentally, and a Model start event is itself a failure.
        sock.bind(("127.0.0.1", 0))
        base = f"http://127.0.0.1:{sock.getsockname()[1]}/v1"
        async with preview(binary, RT_CHAT_BASE_URL=base, RT_CHAT_MODEL="fixture") as (ui, ready):
            assert ready["model"] == "fixture"
            await ui.question(HELP, "help")
            await ui.question(DESKTOP, "desktop")
            await ui.question("what can you do", "help", ("what", "what can", "what can you do"))
            await ui.question("can you see my screen", "desktop",
                              ("can you", "can you see my", "can you see my screen"))
            await ui.question("What’s open?", "windows")
            # Only now provide a fixture, to exercise stale speculation.
            connections = asyncio.Queue()
            async with await asyncio.start_server(
                    lambda r, w: connections.put_nowait((r, w)), sock=sock):
                for text, kind in ((HELP, "help"), (DESKTOP, "desktop")):
                    await speculate(ui, connections)
                    await ui.question(text, kind)
                assert connections.empty(), "Unexpected follow-up planner connection"
            assert len(ui.ids) == 4
            launch = dict(kind="open_app", app="calculator")
            corner = dict(kind="snap_window", app="calculator", layout="top_right")
            left = dict(kind="snap_window", app="calculator", layout="left")
            await ui.preview_actions("Open the calculator.", launch)
            await ui.preview_actions("Move it to the top right.", corner)
            await ui.preview_actions("Move it left.", left)
            await ui.preview_actions("Open Calculator and move it left.", launch, left)
            assert len(ui.ids) == 9
            await ui.preview_actions("List my windows", dict(kind="list_windows"))
            await ui.preview_actions("Focus window one", dict(kind="focus_window", target="window 1"))
            await ui.preview_actions("Move Slack left", dict(kind="place_window", target="slack", layout="left"))
            assert len(ui.ids) == 12
            inspect = dict(kind="inspect_window", target="window 1")
            await ui.preview_actions("Inspect window one", inspect)
            await ui.preview_actions("Click control 1", dict(kind="press_control", number=1))
            await ui.preview_actions("In window one, find undo.", dict(inspect, goal="find undo."))
            assert len(ui.ids) == 15
            await ui.preview_actions("Open Calculator and move it to the top right", launch, corner)
            assert len(ui.ids) == 17
            # The planner fixture is closed. These complete spoken variants
            # still resolve locally, without opening a screenshot review.
            for words in ("How can you help me?", "What can you do right now?",
                          "Hey, what can you help me with, please?"):
                await ui.question(words, "help", (words,))
            for words in ("Hey, can you see my desktop?", "Can you see my desktop, please?"):
                await ui.question(words, "desktop", (words,))
            assert len(ui.ids) == 19

    # An isolated history makes the privacy assertions independent of
    # unrelated previous turns, even when history has a short retention cap.
    connections = asyncio.Queue()
    async with await asyncio.start_server(
            lambda r, w: connections.put_nowait((r, w)), "127.0.0.1", 0) as server:
        base = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1"
        async with preview(binary, RT_CHAT_BASE_URL=base, RT_CHAT_MODEL="fixture") as (ui, ready):
            assert ready["limited"] is False
            await private_commands(ui, connections)

    # Inspect the API handshake only. There are no saved tasks, model warm-up,
    # mic permissions, voice requests or user turns in this fresh environment.
    async with preview(binary, api=True) as (_, ready):
        assert ready["model"] == "gpt-5.4-mini"
        assert ready["pipeline"] == {
            "transcription": "OpenAI · gpt-live-transcribe",
            "planner": "OpenAI · gpt-5.4-mini",
            "background": "OpenAI · gpt-5.4-mini",
            "voice": "OpenAI · gpt-realtime-2.1-mini",
        }


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("Enable assertions and supply at most one helper path.")
    target = sys.argv[1] if len(sys.argv) == 2 else "target/release/realtime-desktop"
    asyncio.run(asyncio.wait_for(main(Path(target).resolve(strict=True)), 30))
    print("Preview questions, stale speculation, Calculator, windows, controls, Chrome, screen and file "
          "commands, local refusals, private history and API configuration passed.")
