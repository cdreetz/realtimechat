"""Reversible, opt-in Mac voice test on a single existing Calculator window.

Use --probe to check the signed helper, the fixture build and the window.
--move-calculator SANDBOX_ID requires the exact speech clip in placement_voice.
The temporary panel receives neither desktop content nor provider credentials.
"""
import asyncio
import base64
import json
import logging
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mac_placement as host
import mac_voice_preview as voice
from mac_placement import Check, require
from placement_relay import Relay


def arguments(argv):
    parser = voice.Options(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--silence-ms", type=int, choices=(0, 20, 40, 60, 80), default=0,
                        help="Leading silence before the unmodified recording, in 20 ms frames.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--probe", action="store_true")
    group.add_argument("--move-calculator", metavar="SANDBOX_ID")
    args = parser.parse_args(argv)
    require(re.fullmatch("[a-f0-9]{64}", args.sha256), "Expected a trusted archive digest.")
    require((args.probe and args.clip is None and not args.silence_ms) or
            (args.clip and re.fullmatch("[a-z0-9]{16,48}", args.move_calculator or "")),
            "Expected a Prime sandbox and the fixed PCM fixture for live control only.")
    args.preview = None
    args.stop_after_open = False
    return args


def prepare(args, root, env, row):
    helper = host.prepare(args, root, env, row)
    app = root / host.acceptance.NAME
    require(int(row["build"]) >= 33 and host.acceptance.signing.verify(app), "Unexpected signing policy.")
    row["stage"] = "compile_panel"
    mac = HERE.parent / "packaging/macos"
    subprocess.run(["/usr/bin/nice", "-n", "15", "/usr/bin/swiftc", "-swift-version", "5",
                    "-parse-as-library", "-O", "-D", "RT_CALCULATOR_PANEL",
                    mac / "Session.swift", mac / "VoicePreview.swift", HERE / "CalculatorPanel.swift",
                    "-framework", "WebKit", "-framework", "AppKit", "-o", root / "CalculatorPanel"],
                   cwd=root, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, timeout=45, check=True)
    return helper


async def read_line(stream):
    line = await stream.readline()
    if line.startswith(b"PANEL_ERROR "):
        error = re.fullmatch(rb"PANEL_ERROR (input|navigation|guard|webkit|panel|mic|capture|cadence|"
                             rb"transcript|open|place|final|planner|answer|pcm|release|followup|proposal|"
                             rb"stop|clean|report|late|timeout|closed)\n", line)
        raise Check("Panel failure at " + (error[1].decode("ascii") if error else "unknown"))
    return line


async def receipts(proc, observer, row):
    for step in ("open", "place", "followup"):
        row["stage"] = step
        line = await read_line(proc.stdout)
        require(line == b"VERIFIED " + step.encode("ascii") + b"\n", "Unexpected panel receipt.")
        # Swift verifies the actual text and the UI. Independently confirm
        # the window identity and geometry before accepting the next step.
        await observer.readback(step)
    row["stage"] = "stop"
    line = await read_line(proc.stdout)
    require(line.startswith(b"PANEL_RESULT "), "Missing panel report.")
    row.update(voice.result(b"VOICE_PREVIEW " + line[len(b"PANEL_RESULT "):], 0, require_early=False))
    row["stage"] = "timing"
    require(await read_line(proc.stdout) == b"" and await proc.wait() == 0, "Unexpected panel exit.")
    require(row["place_ms"] < row["final_ms"], "Placement was late.")
    row["stage"] = "final_readback"
    require((await observer.check())["top_right"], "Final placement changed.")


async def panel(helper, root, env, pcm, row, observer):
    link = await asyncio.wait_for(helper.stdout.readline(), 5)
    match = re.fullmatch(rb"http://127\.0\.0\.1:([1-9][0-9]{0,4})/#token=[A-Za-z0-9]{40}\n", link)
    require(match and int(match[1]) <= 65535, "Invalid helper link.")
    await observer.check()
    proc = await asyncio.create_subprocess_exec(
        root / "CalculatorPanel", cwd=root, env=env, limit=4096, stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
    try:
        proc.stdin.write(link + base64.b64encode(pcm) + b"\n")
        await proc.stdin.drain()
        proc.stdin.close()
        await receipts(proc, observer, row)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()


async def live_session(args, helper, env, root, pcm, row, route, observer):
    require(args.move_calculator and not args.probe and observer is not None, "Live session required.")
    port, token, verify = route

    async def guard():
        await observer.check()

    relay = Relay(port, token, before_action=guard, verify_tunnel=verify, preview=False)
    row["stage"] = "relay"
    try:
        async with relay:
            verify()
            private = dict(env, **relay.env, RT_REMOTE_PROFILE=voice.PROFILE)
            async with host.child([helper, "--launcher", "--live"], root, private) as proc:
                panel_env = dict(env, RT_TEST_SILENCE_MS=str(args.silence_ms))
                session = asyncio.create_task(panel(proc, root, panel_env, pcm, row, observer))
                reject = asyncio.create_task(relay.failed.wait())
                exited = asyncio.create_task(proc.wait())
                tasks = (session, reject, exited)
                try:
                    await asyncio.wait(tasks, timeout=voice.TIMEOUT, return_when=asyncio.FIRST_COMPLETED)
                    require(not relay.failed.is_set(), "Relay rejected request.")
                    require(not exited.done() and session.done(), "Helper exited or trial timed out.")
                    await session
                finally:
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        verify()
        voice.check_relay(relay, filtered=True)
    finally:
        row["relay"] = dict(relay.metrics)
        row["evidence"] = relay.evidence
        row["progress"] = relay.progress
        if relay.reason:
            row["relay_refusal"] = relay.reason


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    result = dict(passed=False, stage="arguments")
    try:
        options = arguments(sys.argv[1:])
        result.update(stage="package", live=not options.probe, follow_up=not options.probe)
        if options.move_calculator:
            result["silence_ms"] = options.silence_ms
        host.run(options, result, prepare_host=prepare, live_session=live_session)
        result.update(stage="passed", passed=True)
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
    print(json.dumps(result))
    sys.exit(int(not result["passed"]))
