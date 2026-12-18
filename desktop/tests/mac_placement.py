"""Opt-in, reversible Mac check using a trusted ZIP and a pinned recording.

Run with Python 3.11+ and websockets 15. --probe checks the helper and
the existing window only. --preview SANDBOX_ID has no live desktop.
--move-calculator SANDBOX_ID temporarily focuses an existing Calculator
and requests left placement. --follow-up adds a typed top-right placement
of the same window. The helper never receives the gateway key.
No mic, speaker, screen sharing, personal content, or generated clicks.
"""
import argparse
import asyncio
from contextlib import asynccontextmanager, ExitStack
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import plistlib
import re
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import monotonic

import websockets

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "packaging/macos")]
import acceptance
import connect
from chrome_voice import event
from placement_voice import recording, measure
from remote_action import Check, require


def arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--probe", action="store_true")
    mode.add_argument("--preview", metavar="SANDBOX_ID")
    mode.add_argument("--move-calculator", metavar="SANDBOX_ID")
    parser.add_argument("--clip", type=Path)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--stop-after-open", action="store_true")
    variant.add_argument("--follow-up", action="store_true")
    args = parser.parse_args(argv)
    require(re.fullmatch("[0-9a-f]{64}", args.sha256), "Expected a trusted archive digest.")
    if args.probe:
        require(not args.clip and not args.stop_after_open and not args.follow_up, "Unexpected probe arguments.")
    else:
        require(args.clip and re.fullmatch("[a-z0-9]{16,48}", args.preview or args.move_calculator),
                "Expected a Prime sandbox and the fixed PCM fixture.")
    return args


def prepare(args, root, env, row, *, chrome_observer=False):
    require(sys.platform == "darwin" and os.getuid() == os.geteuid() != 0, "Requires a Mac user session.")
    archive = root / "test.zip"
    require(args.archive.stat().st_size <= 128 * 1024 * 1024, "Invalid archive.")
    archive.write_bytes(args.archive.read_bytes())
    row["archive_sha256"] = acceptance.inspect_archive(archive, args.sha256)
    quiet = dict(env=env, cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                 stderr=subprocess.DEVNULL, timeout=12, check=True)
    subprocess.run(["/usr/bin/ditto", "-x", "-k", archive, root], **quiet)
    app = root / acceptance.NAME
    contents = app / "Contents"
    helper = contents / "Helpers/realtime-desktop"
    info = plistlib.loads((contents / "Info.plist").read_bytes())
    require(info["CFBundleIdentifier"] == "com.cdreetz.RealtimeDesktop"
            and re.fullmatch("[0-9]+", info["CFBundleVersion"]) and helper.resolve() == helper,
            "Unexpected bundle.")
    row["build"] = info["CFBundleVersion"]
    row["helper_sha256"] = sha256(helper.read_bytes()).hexdigest()
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", "--deep", app], **quiet)
    subprocess.run(["/usr/bin/codesign", "--verify", "--strict", helper], **quiet)
    if not args.preview:
        row["stage"] = "host_access"
        subprocess.run([helper, "--check-host"], **quiet)
        row["stage"] = "compile_observer"
        # Compile only the fixed local observer outside the provider session.
        source = "chrome_window_observer.swift" if chrome_observer else "calculator_observer.swift"
        subprocess.run(["/usr/bin/nice", "-n", "15", "/usr/bin/swiftc", "-O",
                        HERE / source, "-o", root / "observer"],
                       cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=40, check=True)
    return helper


@asynccontextmanager
async def child(command, root, env):
    proc = await asyncio.create_subprocess_exec(
        *command, cwd=root, env=env, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL, limit=8192)
    try:
        yield proc
    finally:
        proc.stdin.close()
        try:
            await asyncio.wait_for(proc.wait(), 5)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            raise Check("Child shutdown timed out.") from None
    require(proc.returncode == 0, "Child failed to shut down cleanly.")


class Observer:
    """Retain window identity in one native process, never in the test record."""
    def __init__(self, proc, row):
        self.proc, self.row, self.original = proc, row, None
        self.lock = asyncio.Lock()

    async def ask(self, op):
        async with self.lock:
            request = {"op": op}
            if self.original is not None:
                request["snapshot"] = self.original
            self.proc.stdin.write(json.dumps(request).encode() + b"\n")
            await self.proc.stdin.drain()
            data = json.loads(await asyncio.wait_for(self.proc.stdout.readline(), 3))
        if data.get("ok") is not True:
            code = data.get("error", "")
            if isinstance(code, str) and re.fullmatch("[a-zA-Z_]{1,48}", code):
                self.row["observer_error"] = code
            raise Check("Window could not be independently verified.")
        if "registration_read_retries" in data:
            retries = data["registration_read_retries"]
            require(type(retries) is int and 0 <= retries < 1024, "Invalid observer count.")
            self.row["registration_read_retries"] = retries
        return data

    async def begin(self):
        state = await self.ask("snapshot")
        require(state["original"] and state["focus_safe"], "Unstable starting window.")
        self.original = state["snapshot"]
        self.row.update(initially_left=state["placed"], initially_focused=state["focused"])

    async def check(self):
        state = await self.ask("check")
        right = self.row["follow_up"] and state["top_right"] and "place_verified" in self.row
        require(state["focus_safe"] and (state["original"] or state["placed"] or right),
                "Another window or placement took over.")
        if "open_verified" in self.row:
            require(state["focused"], "Calculator lost focus.")
        if "place_verified" in self.row:
            require(state["placed"] or right, "Placement changed.")
        return state

    async def verify(self, step, detail):
        expected = {"open": ("Focused Calculator", "Calculator is already in front"),
                    "place": ("Placed Calculator on the left without resizing.",),
                    "followup": ("Placed Calculator in the top right without resizing.",)}
        require(detail in expected[step], "Unexpected native receipt.")
        await self.readback(step)

    async def readback(self, step):
        start = monotonic()
        state = await self.check()
        expected_position = {"open": "original", "place": "placed", "followup": "top_right"}[step]
        require(state["focused"] and state[expected_position],
                "Window did not match the receipt.")
        self.row[step + "_verified"] = True
        self.row[step + "_readback_ms"] = round(1000 * (monotonic() - start), 2)

    async def restore(self):
        # Never infer or send target coordinates. The observer can only
        # restore the pinned window from a position it independently proved.
        state = await self.ask("check")
        right = self.row["follow_up"] and state["top_right"] and "place_verified" in self.row
        require(state["original"] or ((state["placed"] or right) and state["focused"]),
                "Window changed externally. Restoration skipped.")
        result = await self.ask("restore")
        self.row.update(position_restored=result["position_restored"],
                        focus_restored=result["focus_restored"])
        require(result["position_restored"] and result["focus_restored"],
                "Could not confirm restoration.")


@asynccontextmanager
async def audio_panel(proc, *, live):
    line = await asyncio.wait_for(proc.stdout.readline(), 5)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:[1-9][0-9]{0,4})/#token=([A-Za-z0-9]{40})\n", line)
    require(link, "Missing helper link.")
    origin, key = (s.decode("ascii") for s in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin, proxy=None,
                                 open_timeout=3, close_timeout=1) as ws:
        async def send(**item):
            await ws.send(json.dumps(item))

        await send(type="auth", token=key)
        ready = await event(ws)
        require(ready["type"] == "ready" and ready["platform"] == "macos"
                and ready["live"] is live and ready["limited"] is False
                and ready["remote"] and ready["model"] == "qwen" and ready["agent"]
                and ready["voice"] and ready["tts"] and not ready["server_tasks"]
                and not ready["local_asr"], "Unexpected helper settings.")
        await send(type="tts", enabled=True)
        await send(type="mic", enabled=True)
        mic, state = await event(ws), await event(ws)
        require(mic["type"] == "mic" and mic["enabled"] and state["type"] == "state"
                and state["state"] == "listening", "Recognizer was not ready.")
        yield ws


async def listen(proc, pcm, row, observer, interrupt):
    async with audio_panel(proc, live=observer is not None) as ws:
        row["stage"] = "recognition_and_actions"
        await measure(ws, pcm, row, verify=observer.verify if observer else None,
                      interrupt=interrupt, followup=row["follow_up"])
        if observer:
            final = await observer.check()
            last = "original" if interrupt else ("top_right" if row["follow_up"] else "placed")
            require(final[last], "Unexpected final placement.")


async def speak(args, helper, env, root, pcm, row, route, observer=None):
    from placement_relay import Relay
    port, token, verify = route
    async def guard():
        await observer.check()

    require(bool(args.preview) is (observer is None), "Unexpected control mode.")
    relay = Relay(port, token, before_action=guard if observer else None, verify_tunnel=verify,
                  preview=observer is None)
    row["stage"] = "relay"
    try:
        async with relay:
            command = [helper, "--launcher"]
            if observer:
                command.append("--live")
            async with child(command, root, dict(env, **relay.env)) as proc:
                session = asyncio.create_task(listen(proc, pcm, row, observer, args.stop_after_open))
                reject = asyncio.create_task(relay.failed.wait())
                try:
                    await asyncio.wait([session, reject], timeout=24, return_when=asyncio.FIRST_COMPLETED)
                    require(not relay.failed.is_set(), "Relay rejected request.")
                    require(session.done(), "Test timed out.")
                    await session
                finally:
                    for task in (session, reject):
                        task.cancel()
                    await asyncio.gather(session, reject, return_exceptions=True)
        verify()
        metrics = relay.metrics
        require(not relay.failed.is_set() and metrics["rejected"] == 0 and metrics["asr_connections"] == 1,
                "Relay detected a protocol failure.")
        if args.stop_after_open:
            require(metrics["chat_requests"] == metrics["asr_finals"] == 0, "Unexpected late answer.")
        else:
            require(metrics["chat_requests"] == metrics["asr_finals"] == 1 and metrics["tts_bytes"] > 0,
                    "Missing speech or conversation.")
    finally:
        row["relay"] = dict(relay.metrics)
        row["evidence"] = relay.evidence
        if relay.reason:
            row["relay_refusal"] = relay.reason


async def exercise(args, helper, env, root, pcm, row, route, *, live_session=speak):
    if args.preview:
        return await speak(args, helper, env, root, pcm, row, route)
    row["stage"] = "window_snapshot"
    async with child([root / "observer"], root, env) as proc:
        observer = Observer(proc, row)
        await observer.begin()
        if args.probe:
            await observer.check()
            return
        require(not row["initially_left"] or args.stop_after_open,
                "Calculator already at target. No change requested.")
        try:
            await live_session(args, helper, env, root, pcm, row, route, observer)
        finally:
            row["restoration_started"] = True
            await observer.restore()


def run(args, row, *, prepare_host=prepare, live_session=speak):
    pcm = None if args.probe else recording(args.clip)
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "tasks"), RT_FORECASTS="0")
        helper = prepare_host(args, root, env, row)
        route = None
        if not args.probe:
            row["stage"] = "private_tunnel"
            def stop(*_):
                raise KeyboardInterrupt
            events = connect.signal_pipe(stack, stop)
            process, port = connect.tunnel(args.preview or args.move_calculator)
            stack.callback(connect.close, process)
            token = connect.read_token(process, lambda: None, events)
            monitor = connect.watch_ssh(process, events, stack)
            require(connect.health(process, monitor, port, token, "qwen", True) in connect.PRIVATE_VISION,
                    "Expected authenticated private profile.")
            route = port, token, lambda: connect.require_tunnel(process, monitor)
        asyncio.run(exercise(args, helper, env, root, pcm, row, route, live_session=live_session))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    options = arguments(sys.argv[1:])
    result = dict(passed=False, partials=0, live=bool(options.move_calculator),
                  interrupted=options.stop_after_open, follow_up=options.follow_up, stage="package")
    try:
        run(options, result)
        result.update(stage="passed", passed=True)
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
    print(json.dumps(result))
    sys.exit(int(not result["passed"]))
