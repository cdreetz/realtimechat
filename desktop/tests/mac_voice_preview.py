"""Run one trusted Mac WebKit speech preview against a pinned private gateway.

Python 3.11+, websockets 15, a logged-in Mac and Prime CLI access required.
python3 -I -B tests/mac_voice_preview.py APP.zip --sha256 DIGEST \
    --preview SANDBOX_ID --clip place.pcm
python3 -I -B tests/mac_voice_preview.py APP.zip --sha256 DIGEST \
    --preview SANDBOX_ID --clip place.pcm --via-bridge

Use the recording from placement_voice.py. No live mode, device audio or
desktop observation. Only the local relay receives the gateway credential.
"""
import argparse
import asyncio
from contextlib import ExitStack, suppress
import json
import logging
import os
from pathlib import Path
import plistlib
import re
import signal
import sys
from tempfile import TemporaryDirectory, TemporaryFile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_placement
from mac_placement import acceptance, connect
from placement_relay import Relay
from placement_voice import recording
from remote_action import Check, require

PROFILE = "prime-vision-small-en-v1"
TIMEOUT = 35
CLOCK = ("transcript_ms", "open_ms", "place_ms", "final_ms", "answer_ms", "pcm_ms")
TIMES = (*CLOCK, "followup_ms", "stop_ms")
FLAGS = ("recognized", "on_topic", "interrupted", "clean")


class Options(argparse.ArgumentParser):
    def error(self, message):
        raise Check("Invalid arguments. Use --help.")


def arguments(argv):
    parser = Options(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--preview", metavar="SANDBOX_ID", required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--via-bridge", action="store_true",
                        help="Require the signed Build 33+ Launch Services preview bridge.")
    args = parser.parse_args(argv)
    require(re.fullmatch("[0-9a-f]{64}", args.sha256)
            and re.fullmatch("[a-z0-9]{16,48}", args.preview), "Invalid archive digest or sandbox ID.")
    return args


def prepare(args, root, env, row):
    # A nonempty preview option is what keeps the shared extractor out of
    # its live host-access and window-observer branches.
    require(args.preview, "Preview required.")
    helper = mac_placement.prepare(args, root, env, row)
    app = root / acceptance.NAME
    launcher = app / "Contents/MacOS/RealtimeDesktop"
    plist = app / "Contents/Info.plist"
    if args.via_bridge:
        bridge = app / "Contents/Helpers/LaunchBridge"
        require(app.is_dir() and app.resolve() == app
                and helper == app / "Contents/Helpers/realtime-desktop"
                and plist.is_file() and plist.resolve() == plist
                and all(path.is_file() and path.resolve() == path and os.access(path, os.X_OK)
                        for path in (launcher, helper, bridge)),
                "Invalid preview bridge bundle.")
    info = plistlib.loads(plist.read_bytes())
    if args.via_bridge:
        require(int(row["build"]) >= 33 and info.get("CFBundleVersion") == row["build"]
                and info.get("CFBundleIdentifier") == acceptance.signing.APP_ID
                and info.get("RTLaunchBridge") is True and info.get("RTBridgePanelReady") is True,
                "Expected a panel-ready preview bridge.")
    require(int(row["build"]) >= 32 and launcher.is_file() and launcher.resolve() == launcher
            and info["CFBundleExecutable"] == launcher.name and info["CFBundlePackageType"] == "APPL"
            and acceptance.signing.verify(app), "Expected a signed voice preview build.")
    return launcher, helper


def result(line, status, *, require_early=True):
    """Never return free-form app output, even on malformed or failed runs."""
    if status:
        code = re.fullmatch(rb"VOICE_PREVIEW_ERROR (setup|timeout|web|stopped|invalid|child|navigation|closed)\n", line)
        raise Check("Native preview failed: " + (code[1].decode("ascii") if code else "unknown"))
    data = re.fullmatch(rb"VOICE_PREVIEW (\{[ -~]+\})\n", line)
    require(data and len(line) <= 2048, "Invalid preview output.")

    def unique(pairs):
        require(len(dict(pairs)) == len(pairs), "Duplicate preview field.")
        return dict(pairs)

    item = json.loads(data[1], object_pairs_hook=unique)
    require(set(item) == set(TIMES + FLAGS) and all(item[key] is True for key in FLAGS),
            "Incomplete preview.")
    require(all(type(item[key]) in (int, float) and 0 <= item[key] <= TIMEOUT * 1000 for key in TIMES)
            and item["transcript_ms"] <= item["open_ms"] <= item["place_ms"]
            and item["transcript_ms"] <= item["final_ms"] <= item["answer_ms"] <= item["pcm_ms"]
            and (not require_early or item["place_ms"] < item["final_ms"]), "Unexpected speech or preview timing.")
    return item


def check_relay(relay, *, filtered=False):
    m = relay.metrics
    require(not relay.failed.is_set() and m["rejected"] == 0
            and 0 <= m["withheld"] <= (16 if filtered else 0)
            and m["asr_connections"] == m["asr_commits"] == m["asr_finals"] == 1
            and m["asr_partials"] >= 2 and m["asr_bytes"] > 0 and m["asr_bytes"] % 960 == 0
            and m["chat_requests"] == m["tts_connections"] == 1 and m["tts_bytes"] > 0
            and m["tts_speaks"] >= 1 and m["tts_speaks"] - m["tts_done"] in (0, 1),
            "Unexpected private relay traffic.")


async def diagnostics(stream, row):
    while True:
        try:
            line = await stream.readline()
        except ValueError:
            continue  # Discard oversized OS diagnostics.
        if not line:
            return
        stage = re.fullmatch(
            rb"VOICE_PREVIEW_FAILURE (input|guard|webkit|panel|mic|capture|cadence|transcript|open|place|"
            rb"final|planner|answer|pcm|release|followup|proposal|stop|clean|report)\n", line)
        if stage:
            row["failure_stage"] = stage[1].decode("ascii")


async def exchange(proc, row):
    drain = asyncio.create_task(diagnostics(proc.stderr, row))
    try:
        line = await proc.stdout.readline()
        require(not await proc.stdout.read(1), "Unexpected extra output.")
        status = await proc.wait()
        await drain
        item = result(line, status)
        require("failure_stage" not in row, "Conflicting preview status.")
        return item
    finally:
        drain.cancel()
        await asyncio.gather(drain, return_exceptions=True)


async def preview(launcher, root, env, pcm, route, row, *, via_bridge=False):
    port, token, verify = route
    command = [launcher, "--voice-preview"]
    if via_bridge:
        app = root / acceptance.NAME
        command = [app / "Contents/Helpers/LaunchBridge", "--voice-preview", str(app)]
    relay = Relay(port, token, verify_tunnel=verify, preview=True)
    try:
        async with relay:
            verify()
            # One seekable, unlinked descriptor gives Swift a full read and
            # immediate EOF without relying on a pipe's buffer capacity.
            with TemporaryFile(dir=root) as fixture:
                fixture.write(pcm)
                fixture.seek(0)
                proc = await asyncio.create_subprocess_exec(
                    *command, cwd=root, start_new_session=True, limit=8192,
                    env=dict(env, **relay.env, RT_REMOTE_PROFILE=PROFILE), stdin=fixture,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
            session = asyncio.create_task(exchange(proc, row))
            refusal = asyncio.create_task(relay.failed.wait())
            try:
                # Allow the native watchdog to return a sanitized failure and
                # drain the child before the outer process deadline.
                budget = TIMEOUT + 5 + (12 if via_bridge else 0)  # Launch Services startup.
                await asyncio.wait((session, refusal), timeout=budget, return_when=asyncio.FIRST_COMPLETED)
                require(not relay.failed.is_set(), "Relay rejected preview.")
                require(session.done(), "Native preview timed out.")
                row.update(await session)
            finally:
                for task in (session, refusal):
                    task.cancel()
                if proc.returncode is None:
                    with suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    await asyncio.wait_for(proc.wait(), 3)
                await asyncio.gather(session, refusal, return_exceptions=True)
        verify()
        check_relay(relay)
    finally:
        row["relay"] = dict(relay.metrics)
        row["evidence"] = relay.evidence
        row["progress"] = relay.progress
        if relay.reason:
            row["relay_refusal"] = relay.reason


def run(args, row):
    row["via_bridge"] = args.via_bridge
    pcm = recording(args.clip)
    with ExitStack() as stack:
        root = Path(stack.enter_context(TemporaryDirectory())).resolve()
        env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "tasks"), RT_FORECASTS="0")
        row["stage"] = "package"
        launcher, helper = prepare(args, root, env, row)
        row["stage"] = "private_tunnel"

        def stop(*_):
            raise KeyboardInterrupt

        events = connect.signal_pipe(stack, stop)
        process, port = connect.tunnel(args.preview)
        stack.callback(connect.close, process)
        token = connect.read_token(process, lambda: None, events)
        monitor = connect.watch_ssh(process, events, stack)
        require(connect.health(process, monitor, port, token, "qwen") == PROFILE,
                "Expected the pinned private gateway.")
        row["stage"] = "native_preview"
        try:
            route = port, token, lambda: connect.require_tunnel(process, monitor)
            asyncio.run(preview(launcher, root, env, pcm, route, row, via_bridge=args.via_bridge))
            row["stage"] = "shutdown"
            # Foundation may start the bundled helper in a separate group.
            # Check ownership of this unique extraction, never other installs.
            binaries = [launcher, helper]
            bridge = root / acceptance.NAME / "Contents/Helpers/LaunchBridge"
            if bridge.is_file():
                binaries.append(bridge)
            elif args.via_bridge:
                raise Check("Missing preview bridge after launch.")
            status, owners = acceptance.run(["/usr/sbin/lsof", "-nP", "-t", "--", *binaries],
                                             root, timeout=4, capture="owners")
            require(status == 1 and not owners, "Extracted preview still running.")
            row["closed"] = True
        except BaseException:
            acceptance.stop_extracted(root / acceptance.NAME, root)
            raise


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    report = dict(stage="arguments", live=False, passed=False)
    try:
        options = arguments(sys.argv[1:])
        report["stage"] = "recording"
        run(options, report)
        report.update(stage="passed", passed=True)
    except (Exception, KeyboardInterrupt) as exc:
        report["error"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
    print(json.dumps(report))
    sys.exit(int(not report["passed"]))
