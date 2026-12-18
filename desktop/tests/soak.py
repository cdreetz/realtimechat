"""Exercise one preview server through repeated authenticating clients on Linux."""
import argparse
import asyncio
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time
from urllib.parse import urlsplit

import websockets


def elapsed(start):
    return (time.perf_counter_ns() - start) / 1e6


def stats(values):
    ordered = sorted(values)
    return {"n": len(values), "p50": round(statistics.median(values), 3),
            "p95": round(ordered[math.ceil(.95 * len(values)) - 1], 3),
            "max": round(ordered[-1], 3)}


def resources(pid):
    path = Path("/proc") / str(pid)
    status = dict(line.split(":", 1) for line in (path / "status").read_text().splitlines())
    # smaps_rollup avoids per-CPU accounting delays in VmRSS.
    rollup = (path / "smaps_rollup").read_text().splitlines()
    rss = next(int(line.split()[1]) for line in rollup if line.startswith("Rss:"))
    return {"rss_kib": rss, "fds": len(list((path / "fd").iterdir())),
            "threads": int(status["Threads"])}


def event(delta, reason=None):
    payload = {"choices": [{"delta": delta, "finish_reason": reason}]}
    return ("data: " + json.dumps(payload) + "\n\n").encode()


class Fixture:
    """Hold an HTTP response after its first bytes until the panel releases it."""

    def __init__(self):
        self.calls = Counter()
        self.held = {}
        self.failure = None

    def hold(self, text):
        assert text not in self.held
        started, release, sent = asyncio.Event(), asyncio.Event(), asyncio.Event()
        self.held[text] = (started, release, sent)
        return started

    async def release(self, text):
        started, release, sent = self.held[text]
        assert started.is_set()
        release.set()
        await sent.wait()
        del self.held[text]
        self.check()

    def check(self):
        if self.failure:
            raise self.failure

    async def serve(self, reader, writer):
        gate = None
        try:
            headers = (await reader.readuntil(b"\r\n\r\n")).lower().splitlines()
            assert headers[0].startswith(b"post /v1/chat/completions ")
            assert not any(h.startswith(b"authorization:") for h in headers)
            size = next(int(h.split(b":")[1]) for h in headers if h.startswith(b"content-length:"))
            request = json.loads(await reader.readexactly(size))
            messages = request["messages"]
            if request["stream"]:
                assert len(messages) <= 14 and messages[-1]["role"] == "user"
                text = messages[-1]["content"]
                index = int(text.split()[-1].rstrip("?"))
                if text == f"Use your tools on task number {index}":
                    assert request["tools"]
                    gate = self.held[text]
                    self.calls["stopped"] += 1
                    first = event({"content": f"pending {index}"})
                    call = {"index": 0, "function": {"name": "open_app",
                            "arguments": json.dumps({"app": "terminal"})}}
                    last = event({"tool_calls": [call]}, "tool_calls")
                else:
                    assert text == f"What is sample {index}?", text
                    self.calls["answered"] += 1
                    first = event({"content": f"sample {index}"})
                    last = event({"content": " complete"}, "stop")
                last += b"data: [DONE]\n\n"
                mime = "text/event-stream"
            else:
                assert "tools" not in request and len(messages) in (2, 4)
                text = messages[1]["content"]
                assert text.startswith("worker ")
                if len(messages) == 2:
                    gate = self.held[text]
                    self.calls["draft"] += 1
                    output = "draft " + text
                else:
                    assert messages[2]["content"] == "draft " + text
                    self.calls["review"] += 1
                    output = "checked " + text
                payload = json.dumps({"choices": [{"message": {"content": output},
                                                    "finish_reason": "stop"}]}).encode()
                first, last = payload[:10], payload[10:]
                mime = "application/json"
            writer.write((f"HTTP/1.1 200 OK\r\nContent-Type: {mime}\r\nConnection: close\r\n"
                          f"Content-Length: {len(first)+len(last)}\r\n\r\n").encode() + first)
            await writer.drain()
            if gate:
                gate[0].set()
                await gate[1].wait()
            else:
                await asyncio.sleep(.002)
            writer.write(last)
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError) as error:
            # A stopped turn can close the transport before the late tool call.
            if not gate or not gate[1].is_set():
                self.failure = error
        except Exception as error:
            self.failure = error
        finally:
            if gate:
                gate[2].set()
            writer.close()


class Panel:
    def __init__(self, ws, fixture, samples, origin, token):
        self.ws, self.fixture, self.samples = ws, fixture, samples
        self.port, self.token = urlsplit(origin).port, token
        self.task = None
        self.busy = False

    async def send(self, **data):
        await self.ws.send(json.dumps(data))

    async def expect(self, kind, **fields):
        while True:
            msg = json.loads(await self.ws.recv())
            self.fixture.check()
            actual = msg["type"]
            if actual == "native_stop":
                await self.send(type="ack_stop", id=msg["id"])
                continue
            if actual == "tasks":
                assert len(msg["items"]) <= 1, msg
                self.task = next(iter(msg["items"]), None)
            if actual == kind:
                assert fields.items() <= msg.items(), (kind, fields, msg)
                return msg
            # Never skip an unexpected action, final, stale token or error,
            # including while waiting on task events or a fresh transcript.
            assert actual in ("metric", "preview", "state", "tasks", "mic", "clear_audio"), (
                "unexpected event waiting for", kind, msg)

    async def begin(self, text, final=True):
        assert not self.busy
        self.busy = True
        self.start = time.perf_counter_ns()
        await self.send(type="text", text=text, final=final)
        await self.expect("transcript", text=text, final=final)

    async def finish(self, text, group="preview"):
        assert self.busy
        while True:
            reply = await self.expect("reply")
            assert text.startswith(reply["text"]), reply
            if reply["final"]:
                assert reply["text"] == text
                break
        duration = elapsed(self.start)
        self.samples["turn"].append(duration)
        self.samples[group].append(duration)
        await self.expect("state", state="idle")
        self.busy = False

    async def native_stop(self):
        reader, writer = await asyncio.open_connection("127.0.0.1", self.port)
        try:
            writer.write((f"POST /stop HTTP/1.1\r\nHost: 127.0.0.1:{self.port}\r\n"
                          f"Authorization: Bearer {self.token}\r\nContent-Length: 0\r\n"
                          "Connection: close\r\n\r\n").encode())
            await writer.drain()
            assert b" 204 " in await reader.readline()
        finally:
            writer.close()
            await writer.wait_closed()

    async def stop(self, native=False, approval=None):
        assert self.busy
        start = time.perf_counter_ns()
        request = asyncio.create_task(self.native_stop()) if native else None
        try:
            if not native:
                await self.send(type="stop")
            if approval is not None:
                await self.expect("action", id=approval, status="cancelled")
            await self.expect("clear_audio")
            duration = elapsed(start)
            self.samples["cancel"].append(duration)
            self.samples["native_stop" if native else "panel_stop"].append(duration)
            await self.expect("state", state="idle")
            self.busy = False
        finally:
            if request:
                await request

    async def propose(self, payload):
        await self.begin("Type in Notes: " + payload)
        action = {"kind": "type_text", "app": "notes", "text": payload}
        return (await self.expect("action", action=action, status="approval"))["id"]

    async def executed(self, app, kind="open_app", early=False, **args):
        action = {"kind": kind, "app": app, **args}
        first = await self.expect("action", action=action, status="running", early=early)
        await self.expect("action", id=first["id"], action=action, status="done", early=early)
        return first["id"]

    async def interrupt(self, index, native):
        text = f"Use your tools on task number {index}"
        self.fixture.hold(text)
        await self.begin(text)
        await self.expect("reply", text=f"pending {index}", final=False)
        await self.stop(native)
        await self.fixture.release(text)


@asynccontextmanager
async def connect(origin, token, fixture, samples):
    started = time.perf_counter_ns()
    async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin,
                                  close_timeout=1) as ws:
        panel = Panel(ws, fixture, samples, origin, token)
        await panel.send(type="auth", token=token)
        await panel.expect("ready", live=False, agent=True, voice=False, tasks=True)
        await panel.expect("tasks")
        samples["connect"].append(elapsed(started))
        yield panel


PREVIEW = "Preview only. No desktop changes."


async def cycle(index, origin, token, fixture, samples):
    """Ten turns, two connections and one durable worker on the same server."""
    name = f"worker {index}"
    started = fixture.hold(name)
    async with connect(origin, token, fixture, samples) as a:
        assert a.task is None
        await a.send(type="task", op="submit", objective=name)
        while a.task is None:  # The initial empty store may publish twice.
            await a.expect("tasks")
        assert a.task["objective"] == name and a.task["status"] == "running"
        task_id = a.task["id"]
        await started.wait()
        abandoned = await a.propose(f"abandoned {index}")
        # Deliberately close with a live approval and an unfinished worker.

    async with connect(origin, token, fixture, samples) as b:
        assert b.task == a.task
        denied = await b.propose(f"denied {index}")
        await b.send(type="approve", id=abandoned, allow=True)
        await b.send(type="approve", id=denied, allow=False)
        await b.expect("action", id=denied, status="cancelled")
        assert abandoned != denied, "approval ID reused across authenticated sessions"
        await b.finish("Declined.")
        await b.interrupt(index * 2, native=False)

        # Stop affects the conversation. The worker survives until cancellation
        # on its own row, or completes both draft and review.
        if index % 2:
            await b.send(type="task", op="cancel", id=task_id)
            await b.expect("tasks")
            assert b.task["id"] == task_id and b.task["status"] == "cancelled"
        await fixture.release(name)
        if not index % 2:
            await b.expect("tasks")
            assert b.task["id"] == task_id and b.task["status"] == "done"
            assert b.task["output"] == "checked " + name
        await b.send(type="task", op="forget", id=task_id)
        await b.expect("tasks", items=[])

        await b.begin(f"What is sample {index}?")
        await b.expect("reply", text=f"sample {index}", final=False)
        await b.finish(f"sample {index} complete", group="planner")

        await b.begin("Open calculator")
        await b.executed("calculator")
        await b.finish(PREVIEW)

        stopped = await b.propose(f"stopped {index}")
        await b.stop(approval=stopped)
        accepted = await b.propose(f"accepted {index}")
        await b.send(type="approve", id=stopped, allow=True)
        await b.send(type="approve", id=accepted, allow=True)
        await b.send(type="approve", id=accepted, allow=True)
        assert accepted != stopped
        assert await b.executed("notes", "type_text", text=f"accepted {index}") == accepted
        await b.finish(PREVIEW)

        await b.begin("Open the calculator", final=False)
        for text, final in [("Open the calculator and open", False),
                            ("Open the calculator and open the editor on the left", True)]:
            await b.send(type="text", text=text, final=final)
            await b.expect("transcript", text=text, final=final)
            if not final:
                await b.executed("calculator", early=True)
        await b.executed("editor")
        await b.executed("editor", "snap_window", layout="left")
        await b.finish(PREVIEW)

        await b.interrupt(index * 2 + 1, native=True)
        await b.begin("Open editor")
        await b.executed("editor")
        await b.finish(PREVIEW)
        # A final round trip catches duplicate events after the last reply.
        await b.send(type="mic", enabled=False)
        await b.expect("mic", enabled=False)
        await b.expect("state", state="idle")
        assert not b.busy and b.task is None


async def exercise(process, args, fixture):
    link = (await asyncio.wait_for(process.stdout.readline(), 10)).decode().strip()
    origin, _, token = link.partition("/#token=")
    assert origin.startswith("http://127.0.0.1:") and token
    warm, measured = args.warmup // 10, args.turns // 10
    samples, snapshots = defaultdict(list), []
    started = time.perf_counter_ns()
    for index in range(warm + measured):
        try:
            await asyncio.wait_for(cycle(index, origin, token, fixture, samples), 12)
        except Exception as exc:
            fixture.check()
            raise RuntimeError(f"Cycle {index} failed after {index*10} turns") from exc
        fixture.check()
        assert not fixture.held
        n = index + 1
        expected = Counter(stopped=2*n, answered=n, draft=n, review=(n+1)//2)
        assert fixture.calls == expected, (fixture.calls, expected)
        count = n - warm
        if count >= 0 and (count % max(1, measured // 20) == 0 or count == measured):
            # Sample comparable idle states after both controller sockets
            # have closed. No per-turn sleeps.
            await asyncio.sleep(.02)
            snapshots.append({"turns": count * 10, **resources(process.pid)})
            if count == 0:
                samples.clear()
                started = time.perf_counter_ns()
            if count % 100 == 0:
                print("idle", snapshots[-1], file=sys.stderr, flush=True)
    assert len(samples["turn"]) == 6 * measured
    assert len(samples["cancel"]) == 3 * measured
    assert len(samples["connect"]) == 2 * measured
    growth = {key: max(row[key] for row in snapshots) - snapshots[0][key]
              for key in ("rss_kib", "fds", "threads")}
    report = {
        "warmup_turns": args.warmup, "measured_turns": args.turns,
        "measured_seconds": round(elapsed(started) / 1000, 3),
        "completed": 6 * measured, "stopped": 3 * measured, "abandoned": measured,
        "worker_jobs": measured, "fixture_requests_including_warmup": dict(fixture.calls),
        "ms": {name: stats(values) for name, values in samples.items()},
        "peak_idle_growth": growth, "idle_samples": snapshots,
    }
    print(json.dumps(report, indent=2), flush=True)
    assert growth["fds"] <= args.fd_budget, "descriptor growth exceeded budget"
    assert growth["rss_kib"] <= args.rss_budget_mib * 1024, "resident growth exceeded budget"


async def main(args, home):
    fixture = Fixture()
    async with await asyncio.start_server(fixture.serve, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        env = {"PATH": os.environ["PATH"], "HOME": home, "RT_STATE_DIR": str(Path(home) / "state"),
               "RT_CHAT_BASE_URL": f"http://127.0.0.1:{port}/v1"}
        process = await asyncio.create_subprocess_exec(
            args.binary, "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE)
        try:
            await exercise(process, args, fixture)
            process.stdin.close()
            assert await asyncio.wait_for(process.wait(), 5) == 0
            fixture.check()
        finally:
            for _, release, _ in fixture.held.values():
                release.set()
            if process.returncode is None:
                process.kill()
                await process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", nargs="?", default="target/release/realtime-desktop")
    parser.add_argument("--turns", type=int, default=200)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--rss-budget-mib", type=int, default=32)
    parser.add_argument("--fd-budget", type=int, default=4)
    options = parser.parse_args()
    if not __debug__ or not sys.platform.startswith("linux"):
        parser.error("Use Linux with Python assertions enabled")
    if any(n < 10 or n % 10 for n in (options.turns, options.warmup)):
        parser.error("Use positive multiples of ten for both turn counts")
    if min(options.rss_budget_mib, options.fd_budget) < 0:
        parser.error("Resource budgets must be nonnegative")
    with tempfile.TemporaryDirectory() as root:
        asyncio.run(main(options, root))
