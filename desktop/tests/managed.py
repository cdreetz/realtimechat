"""Managed GGUF launcher acceptance on Unix. No model, network provider or live desktop."""
import asyncio
from contextlib import asynccontextmanager
import fcntl
from http.server import BaseHTTPRequestHandler
import json
import os
from pathlib import Path
import secrets
import shutil
import signal
from socketserver import ThreadingUnixStreamServer
import stat
import sys
import tempfile
import time

CANARY = "managed-fixture-never-forward"
CANCELLED = "cancelled-during-load"
STATES = {"standby", "loading", "warming", "ready", "restarting", "failed"}


def serve():
    """The test copies itself to the sandbox as an executable llama-server stand-in."""
    home = Path(__file__).parent
    nonce = secrets.token_hex(8)
    monitor = os.getppid()
    # A kernel-held lease identifies even an orphaned process without assuming
    # anything about PID reuse or a container's reaping of dead descendants.
    lease = (home / nonce).open("xb")
    fcntl.flock(lease, fcntl.LOCK_EX)
    role = "unknown"

    def record(kind, **data):
        row = dict(kind=kind, role=role, nonce=nonce, **data)
        with (home / "trace").open("ab", buffering=0) as trace:
            trace.write((json.dumps(row) + "\n").encode())

    def option(name):
        assert sys.argv.count(name) == 1, name
        return sys.argv[sys.argv.index(name) + 1]

    def allowed():
        return (home / (role + ".allow")).exists()

    def pause(marker):
        deadline = time.monotonic() + 6
        while not (home / marker).exists():
            if time.monotonic() >= deadline:
                raise RuntimeError("fixture gate timeout")
            time.sleep(0.01)

    class Server(ThreadingUnixStreamServer):
        daemon_threads = True

        def service_actions(self):
            if (not home.exists() or (home / ("kill-" + nonce)).exists()
                    or (home / "cleanup").exists()):
                os.kill(os.getpid(), signal.SIGKILL)
            marker = home / ("monitor-" + nonce)
            if marker.exists():
                marker.unlink()
                # Signal only our own dedicated monitor. Leave this server
                # and its socket alive for the app to discover and retire.
                if monitor <= 1 or monitor != os.getppid() or monitor != os.getpgrp():
                    raise RuntimeError("missing dedicated model monitor")
                os.kill(monitor, signal.SIGKILL)

        def handle_error(self, _request, _address):
            if not isinstance(sys.exc_info()[1], ConnectionError):
                _, error, frame = sys.exc_info()
                while frame.tb_next:
                    frame = frame.tb_next
                record("invalid", line=frame.tb_lineno, error=type(error).__name__)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def respond(self, data, status=200):
            content = data if isinstance(data, bytes) else json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Content-Type", "text/event-stream" if isinstance(data, bytes)
                             else "application/json")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            assert self.path == "/health" and "authorization" not in self.headers
            if (home / ("stall-" + nonce)).exists():
                record("stalled")
                # Hang this health handler only. The process, accept loop and
                # model endpoint remain responsive until the watchdog acts.
                time.sleep(30)
                return
            ready = allowed()
            record("health", ready=ready)
            self.respond({"status": "ok" if ready else "loading"}, 200 if ready else 503)

        def do_POST(self):
            assert self.path == "/v1/chat/completions" and allowed()
            assert "authorization" not in self.headers and CANARY not in str(self.headers)
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert body["model"] == "local" and CANARY not in str(body)
            assert CANCELLED not in str(body), "cancelled request or history reached the server"
            messages = body["messages"]
            if role == "bg":
                assert "foreground-only" not in str(body) and "tools" not in body
                assert not body["stream"] and len(messages) in (2, 4)
                assert messages[1]["content"].startswith("background-only")
                if len(messages) == 4:
                    assert messages[2]["content"] == "draft"
                record("draft" if len(messages) == 2 else "review")
                text = "draft" if len(messages) == 2 else "verified"
            elif not body["stream"]:
                assert body["max_completion_tokens"] == 1
                assert "foreground-only" not in str(body) and "background-only" not in str(body)
                record("warm", tools="tools" in body)
                pause("warm.allow")
                text = "ready"
            else:
                assert "background-only" not in str(body)
                question = messages[-1]["content"]
                assert "foreground-only" in question
                crash = "crash" in question
                record("inflight" if crash else "stream")
                if crash:
                    pause("never.allow")
                chunk = {"choices": [{"delta": {"content": "Foreground reply."},
                                      "finish_reason": "stop"}]}
                return self.respond(("data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n").encode())
            self.respond({"choices": [{"message": {"content": text}, "finish_reason": "stop"}]})

    try:
        sock = Path(option("--host"))
        role = sock.stem
        assert role in ("fg", "bg") and sock.name == role + ".sock"
        assert sock.parent.parent == Path("/tmp") and sock.parent.name.startswith("rt-")
        parent = sock.parent.lstat()
        assert stat.S_ISDIR(parent.st_mode) and parent.st_uid == os.geteuid()
        assert stat.S_IMODE(parent.st_mode) == 0o700
        assert option("--model") == str(home / "model.gguf") and option("--alias") == "local"
        assert not set(os.environ) - {"HOME", "PATH", "TMPDIR", "LANG", "LC_CTYPE"}
        assert os.environ["HOME"] == os.environ["TMPDIR"] == str(sock.parent)
        assert Path.cwd() == sock.parent.resolve()
        assert CANARY not in str(os.environ) and CANARY not in str(sys.argv)
        cache = sock.parent / ".cache" / "model"
        cache.mkdir(parents=True)
        (cache / "scratch").write_bytes(b"disposable")
        # The external test directory and its event log must survive cleanup.
        (cache / "outside").symlink_to(home, target_is_directory=True)
        # Never unlink the previous socket here. The supervisor must remove
        # a stale endpoint before starting the replacement.
        with Server(str(sock), Handler) as server:
            record("start", socket=str(sock))
            server.serve_forever(poll_interval=0.02)
    except Exception as error:
        record("invalid", line=sys.exc_info()[2].tb_lineno, error=type(error).__name__)
        raise


if __name__ == "__main__" and Path(__file__).name == "fake-server":
    serve()
    raise SystemExit

import websockets


def alive(path):
    with path.open("rb") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


async def until(label, predicate, seconds=5):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() >= deadline:
            raise AssertionError("timeout waiting for " + label)
        await asyncio.sleep(0.01)


class Fixture:
    def __init__(self, home, binary):
        self.home, self.binary = home, binary
        script = home / "fake-server"
        script.write_text(f"#!{sys.executable} -I\n" + Path(__file__).read_text())
        script.chmod(0o700)
        model = home / "model.gguf"
        model.write_bytes(b"GGUF" + bytes(128))
        self.trace = home / "trace"
        self.trace.touch(mode=0o600)
        self.env = dict(PATH=os.environ["PATH"], LANG="C.UTF-8", HOME=str(home),
                        RT_STATE_DIR=str(home / "state"), OPENAI_API_KEY=CANARY,
                        PRIVATE_SENTINEL=CANARY, RT_LLAMA_SERVER=str(script), RT_GGUF_MODEL=str(model))

    def rows(self, kind, role=None):
        rows = [json.loads(line) for line in self.trace.read_bytes().splitlines(keepends=True)
                if line.endswith(b"\n")]
        errors = [r for r in rows if r["kind"] == "invalid"]
        assert not errors, errors
        return [r for r in rows if r["kind"] == kind and (role is None or r["role"] == role)]

    def gate(self, role, enable=True):
        path = self.home / (role + ".allow")
        if enable:
            path.touch()
        else:
            path.unlink()

    def crash(self, role):
        nonce = self.rows("start", role)[-1]["nonce"]
        assert alive(self.home / nonce)
        (self.home / ("kill-" + nonce)).touch()

    def stopped(self):
        return all(not alive(self.home / r["nonce"]) and not Path(r["socket"]).parent.exists()
                   for r in self.rows("start"))

    async def launch(self, env):
        return await asyncio.create_subprocess_exec(
            self.binary, "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)

    async def reject(self, **changes):
        env = {k: v for k, v in {**self.env, **changes}.items() if v is not None}
        app = await self.launch(env)
        try:
            out, err = await asyncio.wait_for(app.communicate(b""), 4)
            assert app.returncode != 0 and not out and err, list(changes)
            assert CANARY.encode() not in err and not self.rows("start")
        finally:
            if app.returncode is None:
                app.kill()
                await app.wait()


class Panel:
    def __init__(self, fixture, app, ws):
        self.fixture, self.app, self.ws = fixture, app, ws
        self.events, self.tasks, self.state = [], {}, {}
        self.reader = asyncio.create_task(self.listen())

    async def listen(self):
        async for raw in self.ws:
            assert CANARY not in raw
            event = json.loads(raw)
            self.events.append(event)
            if event["type"] == "inference":
                self.state = {key: event[key] for key in ("foreground", "background")}
                assert set(self.state.values()) <= STATES
            elif event["type"] == "tasks":
                self.tasks = {task["objective"]: task for task in event["items"]}

    async def wait(self, label, predicate, seconds=5):
        def check():
            if self.reader.done():
                self.reader.result()
                raise AssertionError("controller disconnected")
            self.fixture.rows("invalid")
            return predicate()
        await until(label, check, seconds)

    async def send(self, **event):
        mark = len(self.events)
        await self.ws.send(json.dumps(event))
        return mark

    async def expect(self, mark, kind, **fields):
        await self.wait(kind + " " + str(fields), lambda: any(
            e["type"] == kind and fields.items() <= e.items() for e in self.events[mark:]))

    async def status(self, fg, bg):
        await self.wait(f"{fg}/{bg}", lambda: self.state == dict(foreground=fg, background=bg))

    async def native(self):
        mark = await self.send(type="text", text="Open calculator", final=True)
        await self.expect(mark, "action", status="done",
                          action={"kind": "open_app", "app": "calculator"})
        await self.expect(mark, "reply", final=True)

    async def chat(self, label):
        mark = await self.send(type="text", text="What is foreground-only " + label + "?", final=True)
        await self.expect(mark, "metric", label="Model start")
        return mark

    async def submit(self, label):
        objective = "background-only " + label
        await self.send(type="task", op="submit", objective=objective)
        return objective

    async def verified(self, objective):
        await self.wait("background review", lambda: self.tasks.get(objective, {}).get("status") == "done")
        assert self.tasks[objective]["output"] == "verified"

    async def shutdown(self, crash=False):
        if crash:
            self.app.kill()
        else:
            self.app.stdin.close()
        code = await asyncio.wait_for(self.app.wait(), 5)
        assert code == (-signal.SIGKILL if crash else 0)
        await until("no orphan inference servers", self.fixture.stopped, 3)
        assert CANARY.encode() not in await self.app.stderr.read()


@asynccontextmanager
async def host(binary, reject=False):
    with tempfile.TemporaryDirectory() as temp:
        fixture = Fixture(Path(temp).resolve(), binary)
        app = panel = None
        try:
            if reject:
                await fixture.reject(RT_LLAMA_SERVER=None)
                await fixture.reject(RT_GGUF_MODEL=None)
                await fixture.reject(RT_GGUF_MODEL="model.gguf")
                await fixture.reject(RT_LLAMA_SERVER="fake-server")
                await fixture.reject(RT_LLAMA_SERVER=fixture.env["RT_GGUF_MODEL"])
                await fixture.reject(RT_GGUF_MODEL=str(fixture.home))
                for role in ("CHAT", "WORKER"):
                    for key, value in (("BASE_URL", "http://127.0.0.1:9/v1"), ("MODEL", "local"),
                                       ("API_KEY", CANARY)):
                        await fixture.reject(**{f"RT_{role}_{key}": value})
                await fixture.reject(RT_WARM_PLANNER="1")
            app = await fixture.launch(fixture.env)
            link = (await asyncio.wait_for(app.stdout.readline(), 5)).decode().strip()
            origin, _, token = link.partition("/#token=")
            assert origin.startswith("http://127.0.0.1:") and token, "missing launcher link"
            async with websockets.connect(origin.replace("http:", "ws:") + "/ws", origin=origin,
                                          open_timeout=4, close_timeout=1) as ws:
                panel = Panel(fixture, app, ws)
                mark = await panel.send(type="auth", token=token)
                await panel.expect(mark, "ready", agent=True, tasks=True, live=False)
                await panel.status("loading", "standby")
                await panel.wait("foreground health check", lambda: fixture.rows("health", "fg"))
                assert not fixture.rows("start", "bg")
                yield panel, fixture
        finally:
            # Rescue only our own fake processes after a failed assertion.
            (fixture.home / "cleanup").touch()
            if panel:
                panel.reader.cancel()
                await asyncio.gather(panel.reader, return_exceptions=True)
            if app and app.returncode is None:
                app.kill()
                await asyncio.wait_for(app.wait(), 3)


async def recover_foreground(binary, fault, *, replace_running_copy=False):
    if replace_running_copy:
        # The caller's build and the server fixture stay untouched. A
        # restart must still run the old helper after a package upgrade.
        with tempfile.TemporaryDirectory() as folder:
            installed = Path(folder) / "realtime-desktop"
            shutil.copy2(binary, installed)
            await _recover_foreground(str(installed), fault, installed)
    else:
        await _recover_foreground(binary, fault, None)


async def _recover_foreground(binary, fault, disposable):
    async with host(binary) as (ui, fake):
        for gate in ("bg", "fg", "warm"):
            fake.gate(gate)
        await ui.verified(await ui.submit("before fault"))
        await ui.status("ready", "ready")
        old = fake.rows("start", "fg")[0]["nonce"]
        assert alive(fake.home / old)
        if disposable is not None:
            replacement = disposable.with_suffix(".new")
            replacement.write_bytes(b"placeholder for a replacement package")
            replacement.chmod(0o600)
            os.replace(replacement, disposable)
            assert os.readlink(f"/proc/{ui.app.pid}/exe").endswith(" (deleted)")
        mark = len(ui.events)
        (fake.home / (fault + "-" + old)).touch()
        if fault == "stall":
            await ui.wait("hung health probe", lambda: fake.rows("stalled"), seconds=8)
            await ui.native()
            await ui.verified(await ui.submit("during stalled health"))
        await ui.wait("foreground replacement after " + fault,
                      lambda: len(fake.rows("start", "fg")) == 2, seconds=26 if fault == "stall" else 5)
        assert not alive(fake.home / old), "orphaned model after " + fault
        if fault == "stall":
            assert [r["nonce"] for r in fake.rows("stalled")] == [old] * 3
        await ui.expect(mark, "inference", foreground="restarting", background="ready")
        await ui.status("ready", "ready")
        fresh = await ui.chat("recovered")
        await ui.expect(fresh, "reply", final=True, text="Foreground reply.")
        replacement = fake.rows("start", "fg")[1]["nonce"]
        assert [r["nonce"] for r in fake.rows("stream")] == [replacement]
        assert len(fake.rows("warm")) == 4
        assert len(fake.rows("start", "bg")) == 1
        await ui.verified(await ui.submit("after " + fault))
        await ui.shutdown()


async def cancel_during_load(binary):
    async with host(binary) as (ui, fake):
        await ui.chat(CANCELLED)
        objective = await ui.submit(CANCELLED)
        await ui.wait("worker waiting for its model",
                      lambda: ui.tasks.get(objective, {}).get("status") == "running")
        await ui.status("loading", "loading")
        mark = await ui.send(type="stop")
        await ui.expect(mark, "clear_audio")
        await ui.send(type="task", op="cancel", id=ui.tasks[objective]["id"])
        await ui.wait("cold worker cancellation", lambda: ui.tasks[objective]["status"] == "cancelled")
        for gate in ("bg", "fg", "warm"):
            fake.gate(gate)
        await ui.status("ready", "ready")
        assert not any(e["type"] in ("reply", "error", "action") for e in ui.events[mark:])

        # Complete fresh requests through both gates. The fake also rejects
        # the cancelled prompt in any later message, including chat history.
        fresh = await ui.chat("after warmup")
        await ui.expect(fresh, "reply", final=True, text="Foreground reply.")
        await ui.verified(await ui.submit("after warmup"))
        assert ui.tasks[objective]["status"] == "cancelled"
        await ui.shutdown()
        assert len(fake.rows("warm")) == 2
        assert len(fake.rows("stream")) == len(fake.rows("draft")) == len(fake.rows("review")) == 1


async def reject_model_replacement(binary):
    async with host(binary) as (ui, fake):
        for gate in ("bg", "fg", "warm"):
            fake.gate(gate)
        await ui.status("ready", "standby")
        model = fake.home / "model.gguf"
        original = model.stat()
        replacement = fake.home / "replacement.gguf"
        # Same path, length and modification time, different file identity.
        replacement.write_bytes(b"GGUF" + b"X" * (original.st_size - 4))
        os.utime(replacement, ns=(original.st_atime_ns, original.st_mtime_ns))
        replacement.replace(model)
        assert model.stat().st_ino != original.st_ino

        fake.crash("fg")
        await ui.status("failed", "standby")
        mark = await ui.chat("changed model")
        await ui.expect(mark, "error")
        objective = await ui.submit("changed model")
        await ui.status("failed", "failed")
        await ui.wait("refused changed worker model",
                      lambda: ui.tasks.get(objective, {}).get("status") == "failed")
        await ui.native()
        await ui.shutdown()
        assert len(fake.rows("start")) == 1, "replacement launched with changed model"
        assert len(fake.rows("warm")) == 2
        assert not (fake.rows("stream") or fake.rows("draft") or fake.rows("review"))


async def exercise(binary):
    async with host(binary) as (ui, fake):
        fake.gate("fg")
        fake.gate("warm")
        await ui.status("ready", "standby")
        await ui.native()
        await ui.expect(await ui.chat("no worker"), "reply", final=True, text="Foreground reply.")
        await ui.shutdown()
        assert not fake.rows("start", "bg"), "unused worker model was loaded"

    async with host(binary, reject=True) as (ui, fake):
        await ui.native()
        objective = await ui.submit("cold")
        first = await ui.chat("cold")
        await ui.status("loading", "loading")
        await ui.wait("worker health check", lambda: fake.rows("health", "bg"))
        assert len({Path(r["socket"]).parent for r in fake.rows("start")}) == 2
        fake.gate("bg")
        await ui.status("loading", "ready")
        await ui.verified(objective)
        assert not fake.rows("warm") and not fake.rows("stream")
        fake.gate("fg")
        await ui.status("warming", "ready")
        fake.gate("warm")
        await ui.status("ready", "ready")
        await ui.expect(first, "reply", final=True, text="Foreground reply.")
        assert sorted(r["tools"] for r in fake.rows("warm")) == [False, True]

        crash = await ui.chat("crash")
        await ui.wait("in-flight request", lambda: fake.rows("inflight"))
        fake.gate("fg", False)
        fake.crash("fg")
        await ui.expect(crash, "error")
        await ui.expect(crash, "inference", foreground="restarting", background="ready")
        await ui.wait("replacement", lambda: len(fake.rows("start", "fg")) == 2)
        await ui.native()
        await ui.verified(await ui.submit("during restart"))
        fresh = await ui.chat("fresh")
        fake.gate("fg")
        await ui.status("ready", "ready")
        await ui.expect(fresh, "reply", final=True, text="Foreground reply.")
        assert len(fake.rows("inflight")) == 1, "replayed a crashed model call"
        assert len(fake.rows("stream")) == 2 and len(fake.rows("warm")) == 4
        assert len(fake.rows("start", "bg")) == 1
        assert len(fake.rows("draft")) == len(fake.rows("review")) == 2
        assert len([e for e in ui.events if e["type"] == "error"]) == 1
        state = fake.home / "state"
        assert stat.S_IMODE(state.stat().st_mode) == 0o700
        for file, mode in (("tasks.lock", 0o600), ("tasks.json", 0o600)):
            assert stat.S_IMODE((state / file).stat().st_mode) == mode
        assert CANARY not in (state / "tasks.json").read_text()
        await ui.shutdown()

    async with host(binary) as (ui, fake):
        # No readiness transition between these failures. A waiting chat must
        # fail at the restart budget, leaving the other role and commands usable.
        fake.gate("bg")
        await ui.status("loading", "standby")
        pending = await ui.chat("budget")
        for count in (1, 2, 3):
            await ui.wait("foreground launch", lambda: len(fake.rows("start", "fg")) == count)
            fake.crash("fg")
        await ui.status("failed", "standby")
        await ui.expect(pending, "error")
        await ui.native()
        await ui.verified(await ui.submit("after failure"))
        assert len(fake.rows("start", "fg")) == 3
        assert len(fake.rows("start", "bg")) == 1
        await ui.shutdown()

    async with host(binary) as (ui, fake):
        await ui.submit("before shutdown")
        await ui.wait("worker health check", lambda: fake.rows("health", "bg"))
        await ui.shutdown(crash=True)
    await cancel_during_load(binary)
    await reject_model_replacement(binary)
    await recover_foreground(binary, "monitor")
    if sys.platform == "linux":
        await recover_foreground(binary, "monitor", replace_running_copy=True)
        print("Model monitor recovered after replacing the running Linux helper on disk.")
    await asyncio.wait_for(recover_foreground(binary, "stall"), 26)
    print("Passed managed GGUF startup, role isolation, gated requests, crash recovery, "
          "cold cancellation, model replacement refusal, monitor loss, stalled health, "
          "bounded restarts, configuration, permissions and server cleanup.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions for this test")
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    target = sys.argv[1] if len(sys.argv) > 1 else "target/release/realtime-desktop"
    asyncio.run(asyncio.wait_for(exercise(str(Path(target).resolve())), 75))
