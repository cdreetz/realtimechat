"""Opt-in existing-Chrome test using the signed Mac ZIP, no providers or microphone.

--probe checks only the app, the helper and the window observer. --new-window
requests one new Chrome window on the left and moves it to the right. Add
--cleanup to ask the observer to close just that untouched new window after
both placements pass. A failed run may leave it open. No automatic retries.
"""
import argparse
import asyncio
import json
import logging
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

import websockets

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from desktop_awareness import Panel
from launch_only import finish, no_content, remember
import mac_placement as host
from mac_placement import Check, require


async def verify(observer, command=None):
    """Read ready once, then optionally preflight before left, right and cleanup.

    Preflight is repeatable only before left. The observer never rebases its
    original no-input snapshot or restarts the 12-second safety deadline.
    """
    if command is not None:
        require(command in ("preflight", "activated", "left", "recheck-left", "right", "cleanup",
                            "pair", "recheck-pair", "cleanup-pair"),
                "Invalid observer command.")
        observer.stdin.write(command.encode("ascii") + b"\n")
        await asyncio.wait_for(observer.stdin.drain(), 1)
    response = await asyncio.wait_for(observer.stdout.readline(), 4)
    if response != (b"ready\n" if command is None else b"verified\n"):
        reason = re.fullmatch(rb"failed (session|chrome|focus|identity|bounds|changed|unexpected|input|cleanup|command)\n",
                              response)
        raise Check("Observer refused: " + (reason[1].decode() if reason else "unknown"))


async def exercise(args, root, env, helper, result):
    result["stage"] = "launcher"
    async with host.child([helper, "--launcher", "--live"], root, env) as process:
        line = await asyncio.wait_for(process.stdout.readline(), 5)
        link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([a-zA-Z0-9]{40})\n", line)
        require(link is not None, "Invalid launcher response.")
        origin, token = [part.decode("ascii") for part in link.groups()]
        async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                      open_timeout=3, close_timeout=1) as ws:
            ui = Panel(ws)
            await ui.send(type="auth", token=token)
            await ui.expect("ready", platform="macos", live=True, limited=False, remote=False,
                            voice=False, tts=False, agent=False, tasks=False)
            await ui.barrier()
            result["stage"] = "observe"
            async with host.child([root / "observer"], root, env) as observer:
                await verify(observer)
                result["stage"] = "preflight"
                await verify(observer, "preflight")
                result["preflight_verified"] = True
                if args.probe:
                    return
                for side, mode, text, expected in [
                    ("left", "new_window_at", "Open a new Chrome window on the left.",
                     "Opened a new Google Chrome window. Placed Google Chrome on the left."),
                    ("right", "follow", "Move it right.", "Placed Google Chrome on the right."),
                ]:
                    result["stage"] = side
                    action = {"kind": "chrome", "mode": {mode: side}}
                    start = monotonic()
                    await ui.transcript(text, True)
                    running = await ui.expect("action", action=action, status="running", early=False)
                    ident = remember(ui, running)
                    row = await ui.expect("action", id=ident, action=action, early=False)
                    no_content(row)
                    result[side + "_ms"] = row["ms"]
                    result[side + "_receipt_ms"] = round((monotonic() - start) * 1000, 2)
                    require(row["status"] == "done", "Native action failed.")
                    require(row["detail"] == expected, "Unexpected placement receipt.")
                    await finish(ui, expected)
                    result["stage"] = "check_" + side
                    await verify(observer, side)
                    result[side + "_verified"] = True
                if args.cleanup:
                    result["stage"] = "cleanup"
                    await verify(observer, "cleanup")
                    result["originals_and_focus_restored"] = True
            if not args.probe:
                result["stage"] = "stop"
                await ui.send(type="stop")
                await ui.expect("mic", enabled=False)
                await ui.barrier()


def run():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--probe", action="store_true")
    action.add_argument("--new-window", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    options = parser.parse_args()
    if not __debug__ or options.probe and options.cleanup or not re.fullmatch("[0-9a-f]{64}", options.sha256):
        parser.error("Require assertions, a trusted SHA-256 and --new-window for cleanup.")
    options.preview = False
    logging.disable(logging.CRITICAL)
    result = dict(passed=False, stage="archive", live=options.new_window)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "state"),
                       RT_FORECASTS="0")
            helper = host.prepare(options, root, env, result, chrome_observer=True)
            require(int(result["build"]) >= 39 and host.acceptance.signing.verify(root / host.acceptance.NAME),
                    "Need a signed Build 39 or newer.")
            asyncio.run(exercise(options, root, env, helper, result))
        result.update(passed=True, stage="complete")
    except (Exception, KeyboardInterrupt) as exc:
        result["error"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
    print(json.dumps(result))
    return int(not result["passed"])


if __name__ == "__main__":
    sys.exit(run())
