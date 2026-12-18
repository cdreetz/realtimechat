"""Kill and restart real Rust workers against a local, credential-free HTTP fixture."""
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import sys
import tempfile

import websockets


class Provider:
    """Stream foreground answers and hold selected worker HTTP replies mid-flight."""

    def __init__(self, state):
        self.store = state / "tasks.json"
        self.calls = Counter()
        self.holds = {}
        self.foreground_gate = None
        self.failure = None

    def persisted(self):
        raw = self.store.read_text()
        assert self.store.stat().st_mode & 0o777 == 0o600
        assert not any(v in raw for v in ("fixture-route", "worker-key", "chat-key",
                                          "draft-only", "foreground-only"))
        return {i["objective"]: i for i in json.loads(raw)["items"]}

    def hold(self, name, phase=1):
        started, release = asyncio.Event(), asyncio.Event()
        self.holds[name, phase] = (started, release)
        return started, release

    async def serve(self, reader, writer):
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).decode().lower().splitlines()
            path = headers[0].split()[1]
            fields = dict(h.split(": ", 1) for h in headers[1:] if ": " in h)
            body = json.loads(await reader.readexactly(int(fields["content-length"])))
            if body["stream"]:
                assert path == "/chat/chat/completions"
                assert fields["authorization"] == "bearer chat-key"
                assert "foreground-only" in str(body) and "draft-only" not in str(body)
                if self.foreground_gate:
                    started, release = self.foreground_gate
                    started.set()
                    await release.wait()
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n")
                for content, reason in [("Still ", None), ("responsive.", "stop")]:
                    chunk = {"choices": [{"delta": {"content": content}, "finish_reason": reason}]}
                    writer.write(("data: " + json.dumps(chunk) + "\n\n").encode())
                    await writer.drain()
                writer.write(b"data: [DONE]\n\n")
            else:
                assert path == f"/fixture-route-{self.route}/chat/completions"
                assert fields["authorization"] == "bearer worker-key"
                assert body["model"] == self.model and "tools" not in body
                assert "foreground-only" not in str(body)
                messages = body["messages"]
                assert len(messages) in (2, 4)
                phase = len(messages) // 2
                name = messages[1]["content"]
                if phase == 2:
                    assert messages[2]["content"] == "draft-only " + name
                # The durable running marker must precede each provider call.
                assert self.persisted()[name]["status"] == "running"
                self.calls[name, phase] += 1
                text = ("draft-only " if phase == 1 else "checked ") + name
                answer = json.dumps({"choices": [{"message": {"content": text},
                                                  "finish_reason": "stop"}]}).encode()
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             f"Content-Length: {len(answer)}\r\nConnection: close\r\n\r\n".encode())
                writer.write(answer[:10])
                await writer.drain()
                hold = self.holds.pop((name, phase), None)
                if hold:
                    started, release = hold
                    started.set()
                    await release.wait()
                writer.write(answer[10:])
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # A cancelled worker or killed process can close halfway through a body.
        except Exception as error:
            self.failure = error
        finally:
            writer.close()


class Panel:
    def __init__(self, ws, proc, provider, origin=None, token=None):
        self.ws, self.proc, self.provider = ws, proc, provider
        self.origin, self.token = origin, token
        self.items = {}

    async def send(self, **event):
        await self.ws.send(json.dumps(event))

    async def receive(self):
        item = json.loads(await asyncio.wait_for(self.ws.recv(), 8))
        if self.provider.failure:
            raise self.provider.failure
        assert item["type"] != "error", item
        if item["type"] == "tasks":
            self.items = {i["objective"]: i for i in item["items"]}
        return item

    async def status(self, name, expected):
        while self.items.get(name, {}).get("status") != expected:
            await self.receive()
        if expected == "done":
            assert self.items[name]["output"] == "checked " + name
        return self.items.get(name, {}).get("id")

    async def command(self, op, name, expected):
        properties = {"objective": name} if op == "submit" else {"id": self.items[name]["id"]}
        await self.send(type="task", op=op, **properties)
        return await self.status(name, expected)

    async def crash(self):
        self.proc.kill()
        assert await self.proc.wait() < 0


@asynccontextmanager
async def host(binary, provider, model="alpha", route="primary"):
    provider.model, provider.route = model, route
    state = provider.store.parent
    proc = await asyncio.create_subprocess_exec(binary, "--launcher", env={
        "HOME": str(state.parent), "PATH": os.environ["PATH"], "RT_STATE_DIR": str(state),
        "RT_CHAT_BASE_URL": provider.url + "/chat", "RT_CHAT_API_KEY": "chat-key",
        "RT_WORKER_BASE_URL": provider.url + "/fixture-route-" + route,
        "RT_WORKER_MODEL": model, "RT_WORKER_API_KEY": "worker-key",
    }, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    try:
        link = (await asyncio.wait_for(proc.stdout.readline(), 10)).decode().strip()
        origin, _, token = link.partition("/#token=")
        assert origin.startswith("http://127.0.0.1:") and token
        async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin) as ws:
            panel = Panel(ws, proc, provider, origin, token)
            await panel.send(type="auth", token=token)
            ready = await panel.receive()
            assert ready["tasks"] and ready["live"] is False
            assert (await panel.receive())["type"] == "tasks"
            yield panel
        if proc.returncode is None:
            proc.stdin.close()
            assert await asyncio.wait_for(proc.wait(), 5) == 0
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def fill(panel, prefix):
    # Saturate both slots in different phases. A third item cannot yet have
    # contacted the provider. A fourth is cancelled while still queued.
    gates = []
    for phase in (1, 2):
        name = prefix + str(phase)
        started, release = panel.provider.hold(name, phase)
        await panel.command("submit", name, "running")
        await asyncio.wait_for(started.wait(), 5)
        gates.append(release)
    await panel.command("submit", prefix + "3", "queued")
    await panel.command("submit", prefix + "4", "queued")
    await panel.command("cancel", prefix + "4", "cancelled")
    await panel.send(type="text", text="What is foreground-only?", final=True)
    while True:
        event = await panel.receive()
        if event["type"] == "reply" and event["final"]:
            assert event["text"] == "Still responsive.", event
            break
    await panel.crash()
    for gate in gates:
        gate.set()
    saved = panel.provider.persisted()
    assert [saved[prefix + str(i)]["status"] for i in range(1, 5)] == [
        "running", "running", "queued", "cancelled"]


async def verify(binary, provider):
    async with host(binary, provider) as first:
        await fill(first, "same")
    # A torn temporary file must never override the last durable state.
    temp = provider.store.with_name("tasks.tmp")
    temp.write_bytes(b'{"partial":')
    temp.chmod(0o600)
    async with host(binary, provider) as second:
        await second.status("same3", "done")
        for name in ("same1", "same2"):
            assert second.items[name]["status"] == "interrupted"
        assert provider.calls == Counter({("same1", 1): 1, ("same2", 1): 1, ("same2", 2): 1,
                                          ("same3", 1): 1, ("same3", 2): 1})
        await second.command("retry", "same1", "done")
        await second.command("forget", "same2", None)
        started, release = provider.hold("race")
        task = await second.command("submit", "race", "running")
        await asyncio.wait_for(started.wait(), 5)
        await second.command("cancel", "race", "cancelled")
        assert await second.command("retry", "race", "done") == task
        release.set()
        await fill(second, "model")
    async with host(binary, provider, "beta") as third:
        assert third.items["model3"]["status"] == "interrupted"
        assert "same2" not in third.items and third.items["race"]["output"] == "checked race"
        assert provider.calls["model3", 1] == 0
        await third.command("retry", "model3", "done")
        await fill(third, "route")
    async with host(binary, provider, "beta", "other") as fourth:
        assert fourth.items["route3"]["status"] == "interrupted"
        assert provider.calls["route3", 1] == 0
        await fourth.command("retry", "route3", "done")
        await fourth.command("forget", "same1", None)
    expected = Counter({("race", 1): 2, ("race", 2): 1, ("same1", 1): 1, ("same1", 2): 1})
    for prefix in ("same", "model", "route"):
        for name, phase in [("1", 1), ("2", 1), ("2", 2), ("3", 1), ("3", 2)]:
            expected[prefix + name, phase] += 1
    async with host(binary, provider, "beta", "other") as last:
        assert "same1" not in last.items and "same2" not in last.items
        for name in ("same3", "race", "model3", "route3"):
            assert last.items[name]["output"] == "checked " + name
        assert last.items == provider.persisted()
    if provider.failure:
        raise provider.failure
    assert provider.calls == expected, provider.calls
    print("Passed 3 hard process exits, 5 launches, concurrent foreground streaming, "
          "same-route recovery, model and endpoint changes, cancel, retry, forget and exact request counts.")


async def main(binary, folder):
    provider = Provider(Path(folder) / "tasks")
    async with await asyncio.start_server(provider.serve, "127.0.0.1", 0) as server:
        provider.url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
        await verify(binary, provider)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this test")
    with tempfile.TemporaryDirectory() as temp:
        target = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
        asyncio.run(asyncio.wait_for(main(target, temp), 60))
