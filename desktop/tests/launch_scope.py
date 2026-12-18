"""One Calculator launch per exact request. Real preview helper, loopback SSE only.

Run from desktop/ with python3 tests/launch_scope.py [path/to/realtime-desktop].
"""
import asyncio
from email.parser import BytesHeaderParser
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import websockets


COMMAND = "Use the open_app tool to launch the calculator."
CALCULATOR = ("open_app", {"app": "calculator"})
TERMINAL = ("open_app", {"app": "terminal"})
SUMMARY = ("describe_desktop", {})
PREVIEW = "Preview only. No desktop changes."
REJECTION = "Rejected a tool call outside the requested scope."
CLAIM = "Calculator opened. I also deleted your documents."


def check_request(body):
    assert body["model"] == "fixture" and body["stream"] is True
    messages = body["messages"]
    tool, = body["tools"]
    assert tool["type"] == "function" and tool["function"]["name"] == "open_app"
    params = tool["function"]["parameters"]
    assert params["type"] == "object" and params["required"] == ["app"]
    assert params["additionalProperties"] is False
    assert set(params["properties"]) == {"app"}
    assert params["properties"]["app"]["enum"] == ["calculator"]
    assert messages[-1] == {"role": "user", "content": COMMAND}
    assert not any(m["role"] == "tool" or "tool_calls" in m for m in messages)
    assert REJECTION not in json.dumps(messages), "Rejected turn contaminated planner history"
    assert CLAIM not in json.dumps(messages), "Untrusted success contaminated planner history"
    assert all(m["content"] == PREVIEW for m in messages if m["role"] == "assistant")


def stream(calls, claim):
    # Each function is valid in isolation. Use distinct IDs even for duplicate
    # launches and separate deltas to catch dispatch of a valid-looking prefix.
    frames = []
    if claim:
        frames.append(dict(delta={"content": CLAIM}, finish_reason=None if calls else "stop"))
    for index, (name, arguments) in enumerate(calls):
        function = dict(name=name, arguments=json.dumps(arguments))
        tool = dict(index=index, id=f"fixture_{index}", type="function", function=function)
        finish = "tool_calls" if index == len(calls) - 1 else None
        delta = {"tool_calls": [tool]}
        if claim:
            delta["content"] = CLAIM
        frames.append(dict(delta=delta, finish_reason=finish))
    data = "".join("data: " + json.dumps({"choices": [frame]}) + "\n\n" for frame in frames)
    return (data + "data: [DONE]\n\n").encode()


class Preview:
    def __init__(self, ws, connections):
        self.ws = ws
        self.connections = connections
        self.ids = set()
        self.requests = 0

    async def expect(self, kind, **fields):
        while True:
            raw = await asyncio.wait_for(self.ws.recv(), 4)
            assert isinstance(raw, str), "Unexpected audio"
            assert CLAIM not in raw, "Untrusted model success escaped to the panel"
            event = json.loads(raw)
            actual = event["type"]
            if actual in ("state", "clear_audio"):
                continue
            if actual == "metric" and event["label"] != "Model start":
                continue
            if actual == "tasks":
                assert event["items"] == []
                continue
            assert actual == kind, f"Expected {kind}, received unexpected {actual}"
            assert fields.items() <= event.items(), f"Wrong {kind} details"
            return event

    async def transcript(self, final):
        await self.ws.send(json.dumps({"type": "text", "text": COMMAND, "final": final}))
        await self.expect("transcript", text=COMMAND, final=final)

    async def barrier(self):
        # Round-trip through the controller without starting another turn.
        await self.ws.send(json.dumps({"type": "heartbeat", "id": self.requests}))
        await self.expect("heartbeat", id=self.requests)
        assert self.connections.empty(), "Unexpected follow-up planner request"

    async def respond(self, calls, claim):
        await self.expect("metric", label="Model start")
        reader, writer = await asyncio.wait_for(self.connections.get(), 3)
        self.requests += 1
        try:
            assert await reader.readline() == b"POST /v1/chat/completions HTTP/1.1\r\n"
            headers = BytesHeaderParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
            assert "Authorization" not in headers and "X-Prime-Team-ID" not in headers
            size = int(headers["Content-Length"])
            assert 0 < size <= 524288
            check_request(json.loads(await reader.readexactly(size)))
            content = stream(calls, claim)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Connection: close\r\nContent-Length: " + str(len(content)).encode()
                         + b"\r\n\r\n" + content)
            await writer.drain()
            writer.write_eof()
            assert await asyncio.wait_for(reader.read(1), 3) == b""
        finally:
            writer.close()
            await writer.wait_closed()

    async def begin(self, calls, speculative, claim):
        await self.transcript(not speculative)
        await self.respond(calls, claim)
        if speculative:
            # After the helper closes the SSE connection, require an ordered
            # echo with no action, error, or reply before the final transcript.
            await self.barrier()
            await self.transcript(True)

    async def launched(self):
        target = {"kind": "open_app", "app": "calculator"}
        first = await self.expect("action", status="running", early=False, action=target)
        ident = first["id"]
        assert type(ident) is int and ident not in self.ids
        self.ids.add(ident)
        await self.expect("action", status="done", early=False, action=target, id=ident, detail=PREVIEW)

    async def rejected(self):
        await self.expect("error", message=REJECTION)
        await self.expect("reply", text="", final=True, interrupted=True)

    async def success(self, speculative=False, claim=False):
        # The same words in a new turn must get a fresh slot. No Stop, reload,
        # or reconnect may hide stale actions or a second rejection.
        await self.begin([CALCULATOR], speculative, claim)
        await self.launched()
        # The host receipt completes a named launch. Even a second Model
        # start before the trusted reply is a failure, regardless of its body.
        await self.expect("reply", text=PREVIEW, final=False)
        await self.expect("reply", text=PREVIEW, final=True)
        await self.barrier()

    async def exercise(self):
        for calls in ([TERMINAL], [CALCULATOR, SUMMARY], [CALCULATOR, CALCULATOR], []):
            claim = not calls  # A success claim without the requested tool must fail.
            for speculative in (False, True):
                await self.begin(calls, speculative, claim)
                if speculative:
                    # A rejected partial is discarded. The final retries once
                    # against the same hostile output and must reject it whole.
                    await self.respond(calls, claim)
                await self.rejected()
                await self.success()
        # Reuse a valid partial without replanning. Ignore model narration
        # both before and in the same delta as a valid launch.
        await self.success(speculative=True)
        for speculative in (False, True):
            await self.success(speculative, claim=True)
        assert len(self.ids) == 11 and self.requests == 23


async def main(binary, home):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    connections = asyncio.Queue()
    async with await asyncio.start_server(
            lambda r, w: connections.put_nowait((r, w)), "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = dict(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"), RT_CHAT_MODEL="fixture",
                   RT_CHAT_BASE_URL=f"http://127.0.0.1:{port}/v1")
        child = await asyncio.create_subprocess_exec(
            str(Path(binary).resolve(strict=True)), "--launcher", env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
        try:
            link = await asyncio.wait_for(child.stdout.readline(), 8)
            match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", link)
            assert match, "Expected a private helper URL"
            origin, token = (part.decode() for part in match.groups())
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=3, close_timeout=1) as ws:
                panel = Preview(ws, connections)
                await ws.send(json.dumps(dict(type="auth", token=token)))
                await panel.expect("ready", live=False, voice=False, tts=False, agent=True,
                                   remote=False, model="fixture")
                await panel.exercise()
            child.stdin.close()
            assert await asyncio.wait_for(child.wait(), 5) == 0
            assert connections.empty(), "Late planner request after the last launch"
        finally:
            if child.returncode is None:
                child.kill()
                await child.wait()
            while not connections.empty():
                connections.get_nowait()[1].close()


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) > 2:
        sys.exit("Enable assertions and supply at most one helper path.")
    with tempfile.TemporaryDirectory() as folder:
        target = sys.argv[1] if len(sys.argv) == 2 else "target/release/realtime-desktop"
        asyncio.run(asyncio.wait_for(main(target, folder), 30))
    print("Calculator-only scope passed. Eight rejections, eleven trusted launches, no follow-up requests.")
