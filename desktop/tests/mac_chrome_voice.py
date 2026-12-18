"""Pinned synthetic audio -> private speech -> Mac Chrome and a parallel answer.

Requires Python 3.11+, websockets 15 and a trusted Build 39+ archive.
--preview has no window access. --new-window-and-cleanup opens one new window
in an already-running Chrome. The native observer must prove both placements
before it may close that blank. Errors can leave a window open. No retries.
No microphone, speakers, screenshots, user-supplied text or approval clicks.
"""
import argparse
import asyncio
from contextlib import AsyncExitStack, ExitStack
import json
import logging
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_layout_voice as speech
import mac_chrome_layout as chrome
import mac_placement as host
from chrome_layout_relay import CLIP_SHA, Relay
from mac_placement import Check, connect, require

LEFT = "Opened a new Google Chrome window. Placed Google Chrome on the left."
RIGHT = "Placed Google Chrome on the right."


async def trial(helper, env, root, pcm, row, port, token, tunnel):
    live = row["live"]
    early = row["early_test"]
    if early:
        import early_chrome_voice as paced
        from early_chrome_relay import EarlyRelay
    async with AsyncExitStack() as stack:
        observer = None
        if live:
            row["stage"] = "observer"
            observer = await stack.enter_async_context(host.child([root / "observer"], root, env))
            await chrome.verify(observer)

        async def guard():
            require(not row.get("admitted"), "Duplicate recognition.")
            if live:
                await chrome.verify(observer, "preflight")
            tunnel()
            row["admitted"] = True

        relay_cls = EarlyRelay if early else Relay
        relay = relay_cls(port, token, pcm, verify_tunnel=tunnel, before_action=guard)
        try:
            async with relay:
                row["stage"] = "helper"
                command = [helper, "--launcher"] + (["--live"] if live else [])
                async with host.child(command, root, dict(env, **relay.env)) as proc:
                    async with host.audio_panel(proc, live=live) as ws:
                        row["stage"] = "speech"
                        expected = LEFT if live else speech.PREVIEW
                        if early:
                            ident = await paced.measure(ws, pcm, row, True, receipt=expected)
                        else:
                            start = monotonic()
                            await speech.hear(ws, pcm, row, start, filtered=True)
                            row["stage"] = "answer"
                            ident = await speech.answer(ws, row, start, True, receipt=expected)
                        require(row.get("admitted") and not relay.failed.is_set(),
                                "Final did not pass the speech gate.")
                        if live:
                            row["stage"] = "left"
                            await chrome.verify(observer, "left")
                            row["left_verified"] = True
                        tunnel()
                        require(not relay.failed.is_set(), "Relay refused the answer.")
                        row["stage"] = "follow"
                        await speech.follow(ws, row, True, ident, receipt=RIGHT if live else speech.PREVIEW)
                        if live:
                            row["stage"] = "right"
                            await chrome.verify(observer, "right")
                            row["right_verified"] = True
                            row["stage"] = "cleanup"
                            await chrome.verify(observer, "cleanup")
                            row["originals_and_focus_restored"] = True
                        row["stage"] = "stop"
                        stop = monotonic()
                        await ws.send('{"type":"stop"}')
                        await speech.expect(ws, "mic", enabled=False)
                        await speech.expect(ws, "clear_audio")
                        row["stop_clear_ms"] = speech.ms(stop)
                        await speech.expect(ws, "state", state="idle")
                        await speech.send(ws, type="heartbeat", id=2)
                        await speech.expect(ws, "heartbeat", id=2)
                        row["stop_confirmed"] = True
            row["stage"] = "check"
            tunnel()
            m = relay.metrics
            require(not relay.failed.is_set() and m["rejected"] == 0
                    and (m["asr_partials"] >= 2 if early else m["asr_partials"] == 0)
                    and m["asr_connections"] == m["asr_finals"] == m["chat_requests"] == 1
                    and m["withheld"] > 0 and m["tts_bytes"] > 0, "Invalid provider sequence.")
            if early:
                paced.check_timing(row)
        finally:
            row["relay"] = dict(relay.metrics)
            if relay.reason:
                row["relay_refusal"] = relay.reason


def run(args, row):
    if row["early_test"]:
        from early_chrome_relay import EARLY_SHA as digest
    else:
        digest = CLIP_SHA
    pcm = speech.recording(argparse.Namespace(clip=args.clip, sha256=digest))
    row.update(input_sha256=digest, input_ms=len(pcm) // 48)
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "state"),
                   RT_FORECASTS="0")
        helper = host.prepare(args, root, env, row, chrome_observer=True)
        require(int(row["build"]) >= (40 if row["early_test"] else 39)
                and host.acceptance.signing.verify(root / host.acceptance.NAME),
                "Expected a verified package with this placement mode.")
        row["stage"] = "private_tunnel"

        def cancel(*_):
            raise KeyboardInterrupt

        events = connect.signal_pipe(stack, cancel)
        proc, port = connect.tunnel(args.sandbox)
        stack.callback(connect.close, proc)
        token = connect.read_token(proc, lambda: None, events)
        monitor = connect.watch_ssh(proc, events, stack)

        def tunnel():
            connect.require_tunnel(proc, monitor)

        row["profile"] = connect.health(proc, monitor, port, token, "qwen", True)
        require(row["profile"] in connect.PRIVATE_VISION, "Expected a private gateway.")
        asyncio.run(asyncio.wait_for(trial(helper, env, root, pcm, row, port, token, tunnel), 22))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--sandbox", required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--early-test", action="store_true",
                        help="Use the longer pinned fixture. Allow its exact spoken prefixes before final.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--new-window-and-cleanup", action="store_true")
    args = parser.parse_args()
    if (not __debug__ or not re.fullmatch("[a-z0-9]{24}", args.sandbox)
            or not re.fullmatch("[a-f0-9]{64}", args.sha256)):
        parser.error("Require assertions, a Prime ID and trusted archive digest.")
    logging.disable(logging.CRITICAL)
    row = dict(passed=False, stage="package", live=args.new_window_and_cleanup,
               early_test=args.early_test, partials=[])
    try:
        run(args, row)
        row.update(passed=True, stage="complete")
    except (Exception, KeyboardInterrupt) as exc:
        row["error"] = str(exc) if isinstance(exc, (Check, speech.Check)) else type(exc).__name__
    print(json.dumps(row, separators=(",", ":")))
    return int(not row["passed"])


if __name__ == "__main__":
    sys.exit(main())
