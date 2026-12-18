"""Pinned synthetic audio -> private speech -> Mac Chrome and a parallel answer.

Requires Python 3.11+, websockets 15 and a trusted Build 39+ archive.
--preview has no window access. --new-window-and-cleanup opens one new window
in an already-running Chrome. The native observer must prove both placements
before it may close that blank. Errors can leave a window open. No retries.
For Build 50+, --pair-preview or --pair-and-cleanup uses the pinned two-window
recording. The latter opens two new windows and checks them independently
before asking the observer to close just those two unchanged blank windows.
No microphone, speakers, screenshots, user-supplied text or approval clicks.
Add --early-test --spoken-followup PATH for a second fixed recording on the
same connection. Only the exact final can move the verified new window by
default. Add --endpoint-test to check three matching private updates, with
the second window check before the third matching update is released.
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
PAIR = "Opened two new Google Chrome windows, one on each side."


async def two_turn_trial(helper, env, root, pcm, row, port, token, tunnel, follow):
    from chrome_conversation import conversation, verified
    from two_turn_relay import Guarded

    live = row["live"]
    require(verified(helper) == int(row["build"]), "Unverified packaged helper.")
    right = RIGHT if live else speech.PREVIEW
    observer = None

    async def before_open():
        require(not row.get("admitted") and not relay.failed.is_set(), "Unexpected first admission.")
        if live:
            await chrome.verify(observer, "preflight")
        tunnel()
        row["admitted"] = True

    async def after_left():
        require(row.get("admitted") and not relay.failed.is_set(), "Missing opening admission.")
        if live:
            row["stage"] = "left"
            await chrome.verify(observer, "left")
            row["left_verified"] = True
        tunnel()

    async def before_move():
        require(row.get("admitted") and row["first"].get("complete") and not row.get("move_admitted")
                and not relay.failed.is_set(), "Unexpected motion admission.")
        if live:
            require(row.get("left_verified"), "Unverified left window.")
            await chrome.verify(observer, "recheck-left")
            row["left_rechecked"] = True
        tunnel()
        row["move_admitted"] = True

    async def after_right():
        require(row.get("move_admitted") and not relay.failed.is_set(), "Missing motion admission.")
        if live:
            row["stage"] = "right"
            await chrome.verify(observer, "right")
            row["right_verified"] = True
            row["stage"] = "cleanup"
            await chrome.verify(observer, "cleanup")
            row["originals_and_focus_restored"] = True

    endpoint = row["endpoint_test"]
    relay = Guarded(port, token, tunnel, pcm, follow, before_open, before_move, right,
                    endpoint=endpoint)
    try:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(relay)
            row["stage"] = "helper"
            command = [helper, "--launcher"] + (["--live"] if live else [])
            proc = await stack.enter_async_context(host.child(command, root, dict(env, **relay.env)))
            ws = await stack.enter_async_context(host.audio_panel(proc, live=live))
            if live:
                # Start the fixed 12-second observer window after connecting.
                # No frames have been sent. The first action still needs a
                # preflight after fresh speech and the second an exact match.
                row["stage"] = "observer"
                observer = await stack.enter_async_context(host.child([root / "observer"], root, env))
                await chrome.verify(observer)
            await conversation(ws, relay, pcm, follow, row, left=LEFT if live else speech.PREVIEW,
                               right=right, after_left=after_left, after_right=after_right,
                               endpoint=endpoint)
            row["stop_confirmed"] = True
        tunnel()
        m = relay.metrics
        require(not relay.failed.is_set() and m["rejected"] == 0
                and m["asr_connections"] == m["chat_requests"] == 1
                and m["asr_commits"] == m["asr_finals"] == m["tts_upgrades"] == 2
                and m["tts_speaks"] == m["tts_done"] >= 2 and m["withheld"] > 0
                and m["asr_partials"] >= 2 and bool(row["follow"]["panel_trace"]) == endpoint,
                "Invalid two-turn sequence.")
    finally:
        row["relay"] = {k: v for k, v in relay.metrics.items() if k != "tts_connections"}
        if relay.reason:
            row["relay_refusal"] = relay.reason


async def trial(helper, env, root, pcm, row, port, token, tunnel):
    live = row["live"]
    early = row["early_test"]
    pair = row.get("pair", False)
    if early:
        import early_chrome_voice as paced
        from early_chrome_relay import EarlyRelay, PairRelay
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

        relay_cls = PairRelay if pair else EarlyRelay if early else Relay
        relay = relay_cls(port, token, pcm, verify_tunnel=tunnel, before_action=guard)
        try:
            async with relay:
                row["stage"] = "helper"
                command = [helper, "--launcher"] + (["--live"] if live else [])
                async with host.child(command, root, dict(env, **relay.env)) as proc:
                    async with host.audio_panel(proc, live=live) as ws:
                        row["stage"] = "speech"
                        expected = (PAIR if pair else LEFT) if live else speech.PREVIEW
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
                            first = "pair" if pair else "left"
                            row["stage"] = first
                            await chrome.verify(observer, first)
                            row[first + "_verified"] = True
                        tunnel()
                        require(not relay.failed.is_set(), "Relay refused the answer.")
                        if not pair:
                            row["stage"] = "follow"
                            await speech.follow(ws, row, True, ident, receipt=RIGHT if live else speech.PREVIEW)
                        if live:
                            second = "recheck-pair" if pair else "right"
                            row["stage"] = second
                            await chrome.verify(observer, second)
                            row["pair_rechecked" if pair else "right_verified"] = True
                            row["stage"] = "cleanup"
                            await chrome.verify(observer, "cleanup-pair" if pair else "cleanup")
                            row["originals_and_focus_restored"] = True
                        row["stage"] = "stop"
                        stop = monotonic()
                        await ws.send('{"type":"stop"}')
                        # A pair has no follow-up to drain queued speech.
                        item = await speech.packet(ws)
                        while pair and isinstance(item, bytes):
                            item = await speech.packet(ws)
                        require(isinstance(item, dict) and item["type"] == "mic" and item["enabled"] is False,
                                "Expected mic release without further actions.")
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
    if row.get("pair"):
        from early_chrome_relay import PAIR_SHA as digest
    elif row["early_test"]:
        from early_chrome_relay import EARLY_SHA as digest
    else:
        digest = CLIP_SHA
    pcm = speech.recording(argparse.Namespace(clip=args.clip, sha256=digest))
    if args.spoken_followup:
        from chrome_conversation import read_follow
        follow = read_follow(args.spoken_followup)
        row["spoken_followup"] = True
    row.update(input_sha256=digest, input_ms=len(pcm) // 48)
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "state"),
                   RT_FORECASTS="0")
        helper = host.prepare(args, root, env, row, chrome_observer=True)
        require(int(row["build"]) >= (50 if row.get("pair") else 40 if row["early_test"] else 39)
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
        args_for_trial = (helper, env, root, pcm, row, port, token, tunnel)
        session = (two_turn_trial(*args_for_trial, follow) if args.spoken_followup
                   else trial(*args_for_trial))
        asyncio.run(asyncio.wait_for(session, 22))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--sandbox", required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--spoken-followup", type=Path, help="Use the pinned recording of Move it right.")
    parser.add_argument("--endpoint-test", action="store_true",
                        help="Allow the pinned follow-up at speech end after a verified window recheck.")
    parser.add_argument("--early-test", action="store_true",
                        help="Use the longer pinned fixture. Allow its exact spoken prefixes before final.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--new-window-and-cleanup", action="store_true")
    mode.add_argument("--pair-preview", action="store_true")
    mode.add_argument("--pair-and-cleanup", action="store_true")
    args = parser.parse_args()
    pair = args.pair_preview or args.pair_and_cleanup
    if pair and (args.early_test or args.endpoint_test or args.spoken_followup):
        parser.error("The pair test has a separate fixed recording and no follow-up.")
    args.preview |= args.pair_preview
    if args.spoken_followup and not args.early_test:
        parser.error("A spoken follow-up requires the --early-test recording.")
    if args.endpoint_test and not args.spoken_followup:
        parser.error("The endpoint test requires --spoken-followup.")
    if (not __debug__ or not re.fullmatch("[a-z0-9]{24}", args.sandbox)
            or not re.fullmatch("[a-f0-9]{64}", args.sha256)):
        parser.error("Require assertions, a Prime ID and trusted archive digest.")
    logging.disable(logging.CRITICAL)
    row = dict(passed=False, stage="package", live=args.new_window_and_cleanup or args.pair_and_cleanup,
               early_test=args.early_test or pair, endpoint_test=args.endpoint_test, partials=[], pair=pair)
    try:
        run(args, row)
        row.update(passed=True, stage="complete")
    except (Exception, KeyboardInterrupt) as exc:
        row["error"] = str(exc) if isinstance(exc, (Check, speech.Check)) else type(exc).__name__
    print(json.dumps(row, separators=(",", ":")))
    return int(not row["passed"])


if __name__ == "__main__":
    sys.exit(main())
