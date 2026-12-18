"""Private gateway task recovery with real Rust processes and loopback model fixtures.

From desktop/ run python3 tests/server_tasks.py target/release/rt-gateway MODEL [HELPER]
using a CPU gateway build and an existing Whisper model. No desktop or audio input.
"""
import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from email.parser import BytesHeaderParser
from http.client import HTTPConnection
import json
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import tempfile

import websockets

from gateway import fixture
from recovery import Panel, Provider


HEX = re.compile(r"[0-9a-f]{32}")
KEEP = "keep across helpers"
CANCEL = "cancel held draft"
RETRY = "retry interrupted review"


def private(path, directory=False):
    info = path.lstat()
    assert info.st_uid == os.geteuid()
    assert stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    assert stat.S_IMODE(info.st_mode) == (0o700 if directory else 0o600)


def items(snapshot):
    result = {i["objective"]: i for i in snapshot["items"]}
    assert len(result) == len(snapshot["items"])
    assert len({i["id"] for i in result.values()}) == len(result)
    return result


def mutation(revision, op, **fields):
    return dict(revision=revision, request=dict(op=op, **fields))


class Models(Provider):
    """Serve the gateway's readiness check before using the recovery fixture."""

    route = "private"
    model = "isolated-worker"
    checks = 0

    async def serve(self, reader, writer):
        try:
            raw = await reader.readuntil(b"\r\n\r\n")
            line, fields = raw.split(b"\r\n", 1)
            method, path, _ = line.decode().split()
            headers = BytesHeaderParser().parsebytes(fields)
            worker = path.startswith("/fixture-route-" + self.route + "/")
            key = "worker-key" if worker else "chat-key"
            assert headers.get_all("Authorization") == ["Bearer " + key]
            assert self.token.encode() not in raw
            if method == "GET":
                assert path == ("/fixture-route-" + self.route if worker else "/chat") + "/models"
                self.checks += int(worker)
                data = json.dumps({"data": [{"id": self.model if worker else "planner"}]}).encode()
                writer.write(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                             f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n".encode() + data)
                await writer.drain()
                return

            assert method == "POST"
            body = await reader.readexactly(int(headers["Content-Length"]))
            assert all(secret.encode() not in body for secret in (self.token, "worker-key", "chat-key"))
            if not worker:
                assert all(name.encode() not in body for name in (KEEP, CANCEL, RETRY))
            # Feed the complete request to the existing fixture. It checks
            # isolation, durable running markers and both passes, and lets
            # the test pause the response mid-body at an exact draft/review.
            request = asyncio.StreamReader()
            request.feed_data(raw + body)
            request.feed_eof()
            await super().serve(request, writer)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        except Exception as exc:
            self.failure = exc
        finally:
            writer.close()


class Gateway:
    def __init__(self, port, provider, token):
        self.port, self.provider, self.token = port, provider, token
        self.auth = {"Authorization": "Bearer " + token}
        self.instance = None

    def clean(self, data):
        for value in (self.token, "worker-key", "chat-key", "draft-only", "fixture-route"):
            assert value.encode() not in data, "private fixture data escaped"
        if self.provider.failure:
            raise self.provider.failure

    def request(self, body, headers):
        conn = HTTPConnection("127.0.0.1", self.port, timeout=4)
        try:
            conn.request("GET" if body is None else "POST", "/v1/tasks",
                         body=None if body is None else json.dumps(body),
                         headers={"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            if response.status != 401:
                assert response.getheader("Cache-Control") == "no-store"
            return response.status, response.getheader("ETag"), response.read()
        finally:
            conn.close()

    async def tasks(self, body=None, expected=200, headers=None):
        # The model fixture shares this asyncio loop. Never block it on HTTP.
        code, tag, data = await asyncio.to_thread(self.request, body, self.auth if headers is None else headers)
        self.clean(data)
        assert code in (expected if isinstance(expected, tuple) else (expected,)), (code, expected)
        if code != 200:
            if code == 304:
                assert not data and tag == headers["If-None-Match"]
            assert all(name.encode() not in data for name in (KEEP, CANCEL, RETRY))
            return None
        snapshot = json.loads(data)
        assert HEX.fullmatch(snapshot["revision"]) and HEX.fullmatch(snapshot["instance"])
        assert tag == json.dumps(snapshot["revision"])
        self.instance = self.instance or snapshot["instance"]
        assert self.instance == snapshot["instance"]
        items(snapshot)
        return snapshot

    async def wait_done(self, name):
        # Observe completion while there is no desktop process at all.
        for _ in range(100):
            snapshot = await self.tasks()
            job = items(snapshot)[name]
            if job["status"] == "done":
                assert job["output"] == "checked " + name
                return snapshot
            assert job["status"] == "running"
            await asyncio.sleep(.04)
        raise AssertionError("detached worker did not complete")


@asynccontextmanager
async def gateway(binary, speech, root, token, provider, enabled=True):
    env = dict(HOME=str(root), RT_GATEWAY_TOKEN=token, RT_GATEWAY_PORT="0",
               RT_WHISPER_MODEL=str(speech), **fixture(root),
               RT_CHAT_BASE_URL=provider.url + "/chat", RT_CHAT_API_KEY="chat-key",
               RT_CHAT_MODEL="planner", RT_WORKER_MODEL=provider.model,
               RT_WORKER_BASE_URL=provider.url + "/fixture-route-" + provider.route,
               RT_WORKER_API_KEY="worker-key")
    if enabled:
        env["RT_GATEWAY_STATE_DIR"] = str(provider.store.parent)
    service = await asyncio.create_subprocess_exec(
        str(binary), env=env, stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    api = None
    try:
        line = await asyncio.wait_for(service.stdout.readline(), 20)
        match = re.fullmatch(rb"Listening on 127\.0\.0\.1:(\d+)\n", line)
        assert match, "gateway startup failed"
        api = Gateway(int(match[1]), provider, token)
        yield api
        assert service.returncode is None, "gateway exited unexpectedly"
    finally:
        # Force an unclean exit. Recovery must use durable state, not a
        # graceful shutdown callback in the gateway or the desktop helper.
        if service.returncode is None:
            service.kill()
        out, err = await asyncio.wait_for(service.communicate(), 5)
        if api:
            api.clean(out + err)
            for name in (KEEP, CANCEL, RETRY, "foreground-only"):
                assert name.encode() not in out + err, "gateway logged user content"


class RemotePanel(Panel):
    state = "connecting"
    revision = None

    async def receive(self, reject=False):
        raw = await asyncio.wait_for(self.ws.recv(), 8)
        assert isinstance(raw, str), "unexpected speech"
        self.api.clean(raw.encode())
        event = json.loads(raw)
        assert event["type"] not in {"action", "mic"}, "unexpected helper event"
        assert reject or event["type"] != "error", "unexpected helper error"
        if event["type"] == "tasks":
            self.items = items(event)
            self.revision = event.get("revision")
            if self.items or self.revision:
                assert HEX.fullmatch(self.revision)
        if event["type"] == "task_status":
            self.state = event["state"]
            assert self.state in {"connecting", "ready", "disabled"}
        return event

    async def command(self, op, name, expected):
        if op == "submit":
            await self.send(type="task", op=op, objective=name)
        else:
            assert self.revision
            await self.send(type="task", op=op, id=self.items[name]["id"], revision=self.revision)
        return await self.status(name, expected)

    async def foreground(self):
        await self.send(type="text", text="What is foreground-only?", final=True)
        while True:
            event = await self.receive()
            if event["type"] == "reply" and event["final"]:
                assert event["text"] == "Still responsive."
                return

    async def reject(self, reason, **command):
        await self.send(type="task", **command)
        while True:
            event = await self.receive(reject=True)
            if event["type"] == "error":
                assert reason in event["message"].lower()
                return


@asynccontextmanager
async def helper(binary, api, home, expected="ready"):
    # Never share a cache between clients. A fresh profile must see the same
    # results from the gateway without making its own durable objective copy.
    home.mkdir(mode=0o700)
    env = dict(HOME=str(home), RT_STATE_DIR=str(home / "tasks"),
               RT_REMOTE_BASE_URL=f"http://127.0.0.1:{api.port}/v1",
               RT_REMOTE_MODEL="planner", RT_REMOTE_API_KEY=api.token, RT_REMOTE_TASKS="server")
    proc = await asyncio.create_subprocess_exec(
        str(binary), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        line = await asyncio.wait_for(proc.stdout.readline(), 8)
        api.clean(line)
        link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
        assert link, "preview launch failed"
        origin, token = (s.decode() for s in link.groups())
        async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                      open_timeout=3, close_timeout=1) as ws:
            panel = RemotePanel(ws, proc, api.provider)
            panel.api = api
            await panel.send(type="auth", token=token)
            ready = await panel.receive()
            assert ready["type"] == "ready" and ready["live"] is False
            assert ready["remote"] and ready["tasks"] and ready["server_tasks"]
            assert ready["agent"] and not ready["local_asr"]
            while panel.state != expected or (expected == "ready" and not panel.revision):
                await panel.receive()
            yield panel
        if proc.returncode is None:
            proc.stdin.close()
            assert await asyncio.wait_for(proc.wait(), 5) == 0
    finally:
        if proc.returncode is None:
            proc.kill()
        out, err = await asyncio.wait_for(proc.communicate(), 5)
        api.clean(out + err)
        for path in home.rglob("*"):
            if path.is_file():
                contents = path.read_bytes()
                api.clean(contents)
                for name in (KEEP, CANCEL, RETRY, "foreground-only"):
                    assert name.encode() not in contents, "client retained task or conversation data"


async def access(api):
    empty = await api.tasks()
    assert empty["items"] == []
    rev = empty["revision"]
    body = mutation(rev, "submit", objective=KEEP)
    for headers in ({}, {"Authorization": "Bearer wrong"}, dict(api.auth, Origin="https://example.invalid")):
        await api.tasks(expected=401, headers=headers)
        await api.tasks(body, 401, headers)
    for bad in ({}, {**body, "revision": rev[:-1]}, {**body, "route": "other"},
                mutation(rev, "submit", objective=" "), mutation(rev, "submit", objective="x" * 2049),
                mutation(rev, "forget", id=1), mutation(rev, "cancel", id=1, allow=True)):
        await api.tasks(bad, (400, 422))
    await api.tasks(expected=304, headers={**api.auth, "If-None-Match": json.dumps(rev)})
    assert await api.tasks() == empty and not api.provider.calls
    return rev


def stored(api):
    path = api.provider.store
    private(path.parent, directory=True)
    private(path)
    private(path.parent / "tasks.lock")
    raw = path.read_bytes()
    api.clean(raw)
    assert all(value.encode() not in raw for value in
               ("127.0.0.1", api.provider.model, "foreground-only", api.instance))
    return api.provider.persisted()


async def before_crash(api, binary, root):
    provider = api.provider
    initial = await access(api)
    started, release = provider.hold(KEEP)
    async with helper(binary, api, root / "one") as first:
        assert first.revision == initial
        await first.command("submit", KEEP, "running")
        await asyncio.wait_for(started.wait(), 5)
        # The worker response remains incomplete throughout this exchange.
        await first.foreground()
        assert not release.is_set() and provider.calls == Counter({(KEEP, 1): 1})
        await first.crash()
    release.set()
    completed = await api.wait_done(KEEP)
    assert completed["revision"] != initial
    assert await api.tasks(headers={**api.auth, "If-None-Match": json.dumps(initial)}) == completed
    assert stored(api) == items(completed)

    # Mutate through HTTP with two copies of exactly the same request.
    # A second client must observe only one task and may cancel it.
    started, release = provider.hold(CANCEL)
    submit = mutation(completed["revision"], "submit", objective=CANCEL)
    running = await api.tasks(submit)
    await asyncio.wait_for(started.wait(), 5)
    await api.tasks(submit, 409)
    async with helper(binary, api, root / "two") as second:
        await second.status(KEEP, "done")
        ident = await second.status(CANCEL, "running")
        assert second.items == items(running)
        assert second.revision == running["revision"]
        await second.command("cancel", CANCEL, "cancelled")
        release.set()
        await api.tasks(mutation(running["revision"], "cancel", id=ident), 409)
        assert items(await api.tasks())[CANCEL]["status"] == "cancelled"

        # Exit this helper normally with the review half-written, then kill
        # the gateway itself. No previously received draft is safe to replay.
        started, release = provider.hold(RETRY, phase=2)
        await second.command("submit", RETRY, "running")
        await asyncio.wait_for(started.wait(), 5)
    pending = await api.tasks()
    assert items(pending)[RETRY]["status"] == "running"
    assert stored(api) == items(pending)
    return pending, release


async def after_crash(api, binary, root, previous):
    old = previous["revision"]
    restored = await api.tasks(headers={**api.auth, "If-None-Match": json.dumps(old)})
    assert restored["instance"] != previous["instance"] and restored["revision"] != old
    jobs = items(restored)
    assert jobs[KEEP] == items(previous)[KEEP] and jobs[CANCEL] == items(previous)[CANCEL]
    assert jobs[RETRY]["status"] == "interrupted" and jobs == stored(api)
    ident = jobs[RETRY]["id"]
    assert ident == items(previous)[RETRY]["id"]
    expected = Counter({(KEEP, 1): 1, (KEEP, 2): 1, (CANCEL, 1): 1, (RETRY, 1): 1, (RETRY, 2): 1})
    assert api.provider.calls == expected
    await api.tasks(mutation(old, "retry", id=ident), 409)

    async with helper(binary, api, root / "three") as third:
        await third.status(RETRY, "interrupted")
        assert third.items == jobs and third.revision == restored["revision"]
        assert api.provider.calls == expected
        started, release = api.provider.hold(RETRY)
        assert await third.command("retry", RETRY, "running") == ident
        await asyncio.wait_for(started.wait(), 5)
        # Neither an old gateway snapshot nor an earlier UI view can
        # cancel a later attempt with the same logical identifier.
        for rev in (old, restored["revision"]):
            await api.tasks(mutation(rev, "cancel", id=ident), 409)
            await third.reject("changed", op="cancel", id=ident, revision=rev)
        await third.reject("changed", op="cancel", id=ident)
        assert items(await api.tasks())[RETRY]["status"] == "running"
        release.set()
        await third.status(RETRY, "done")
        await third.command("forget", CANCEL, None)
        assert set(third.items) == {KEEP, RETRY}
        assert stored(api) == third.items == items(await api.tasks())
    expected.update({(RETRY, 1): 1, (RETRY, 2): 1})
    assert api.provider.calls == expected, "unexpected worker replay or review after cancellation"


async def run(gateway_bin, speech, helper_bin, root):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    provider = Models(root / "server")
    provider.token = secrets.token_hex(32)
    async with await asyncio.start_server(provider.serve, "127.0.0.1", 0) as upstream:
        provider.url = f"http://127.0.0.1:{upstream.sockets[0].getsockname()[1]}"
        params = gateway_bin, speech, root, provider.token, provider
        async with gateway(*params, enabled=False) as api:
            await api.tasks(expected=404)
            await api.tasks(mutation("0" * 32, "submit", objective=KEEP), 404)
            async with helper(helper_bin, api, root / "disabled", "disabled") as panel:
                await panel.reject("disabled", op="submit", objective=KEEP)
            assert not provider.calls and not provider.store.exists()
        async with gateway(*params) as api:
            assert provider.checks > 0
            pending, release = await before_crash(api, helper_bin, root)
        release.set()
        checks = provider.checks
        async with gateway(*params) as api:
            assert provider.checks > checks
            await after_crash(api, helper_bin, root, pending)
        if provider.failure:
            raise provider.failure


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (3, 4):
        sys.exit("Enable assertions and supply GATEWAY WHISPER_MODEL [HELPER].")
    binary = Path(sys.argv[1]).resolve(strict=True)
    model = Path(sys.argv[2]).resolve(strict=True)
    desktop = Path(sys.argv[3]) if len(sys.argv) == 4 else binary.with_name("realtime-desktop")
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(asyncio.wait_for(run(binary, model, desktop.resolve(strict=True), Path(folder)), 90))
    print("Server tasks passed authentication, helper exit, worker isolation, restart, retry and stale cancellation")
