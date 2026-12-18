"""Hold a real XCalc launch during a combined request and across two turns.

From desktop/ on Linux run python3 tests/overlap.py [target/release/realtime-desktop].
Requires python3-websockets, xvfb-run, xauth, dbus-run-session, openbox, xprop,
xwininfo, xdotool and xcalc (without gnome-calculator). Each trial owns its X server, bus,
home, window manager and unauthenticated loopback SSE fixture. No real desktop,
provider, credentials, microphone or model are used.
"""
import argparse
import asyncio
from contextlib import asynccontextmanager
from email.parser import BytesHeaderParser
import json
import os
from pathlib import Path
import re
import signal
import sys
import tempfile
from time import perf_counter

import websockets

from awareness_live import (
    LEFT, OPEN, active, child, completed, frame, managed_desktop, query, receipt, visible, wait_for,
)
from desktop_awareness import DESCRIBE, Panel


COMMAND = "Open Calculator and explain gravity"
PLACE = "Open Calculator and move it left"
LEFT_FRAME = (0, 0, 720, 900)
RIGHT_FRAME = (720, 0, 720, 900)
MOVE_RIGHT = "Move it to the right."
RIGHT = {"kind": "snap_window", "app": "calculator", "layout": "right"}
NEXT_QUESTION = "What is gravity?"
FRESH_QUESTION = "What is a comet?"
MODEL = "overlap-fixture"
FIRST = "Gravity"
REST = " pulls masses together."
HTTP = (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
        b"Connection: close\r\n\r\n")


def delta(text, final=False):
    choice = {"delta": {"content": text}, "finish_reason": "stop" if final else None}
    line = "data: " + json.dumps({"choices": [choice]}) + "\n\n"
    return (line + ("data: [DONE]\n\n" if final else "")).encode()


@asynccontextmanager
async def question(connections, expected, *, after_gravity=False):
    reader, writer = await asyncio.wait_for(connections.get(), 3)
    try:
        assert await reader.readline() == b"POST /v1/chat/completions HTTP/1.1\r\n"
        headers = BytesHeaderParser().parsebytes(await reader.readuntil(b"\r\n\r\n"))
        assert "Authorization" not in headers and "X-Prime-Team-Id" not in headers
        size = int(headers["Content-Length"])
        assert 0 < size < 8192
        request = json.loads(await reader.readexactly(size))
        assert set(request) == {"messages", "model", "stream", "max_completion_tokens"}
        assert request["model"] == MODEL and request["stream"] is True
        system, *history, user = request["messages"]
        assert history == ([
            {"role": "user", "content": "explain gravity"},
            {"role": "assistant", "content": FIRST + REST},
        ] if after_gravity else [])
        assert set(system) == {"role", "content"} and system["role"] == "system"
        assert "no tools" in system["content"] and "calculator" not in json.dumps(request).lower()
        assert user == {"role": "user", "content": expected}
        yield reader, writer
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except ConnectionError:
            pass  # An interrupted SSE stream can be reset by the helper.


def stopped(wm):
    assert wm.returncode is None
    return Path(f"/proc/{wm.pid}/stat").read_text().rsplit(") ", 1)[1].startswith("T ")


async def exercise(ui, connections, env, wm, scenario):
    place = scenario.startswith("place_")
    variant = scenario.removeprefix("place_")
    stop = variant in ("stop", "stop_followup")
    failure = variant == "failure"
    early = variant in ("early_next_turn", "early_same_turn")
    separate = variant in ("next_turn", "early_next_turn")
    if place:
        command = PLACE if separate else PLACE + " and explain gravity"
    else:
        command = "Open Calculator" if separate else COMMAND
    assert not visible(env, "XCalc")
    # Only signal the Openbox child on this disposable display. Its absence
    # from the event loop prevents focus verification, not X client creation.
    resumed = False
    wm.send_signal(signal.SIGSTOP)
    try:
        await wait_for(lambda: stopped(wm), "Openbox did not pause")
        start = perf_counter()
        timings = {}

        def mark(label):
            timings[label] = round(1000 * (perf_counter() - start), 2)

        async def unmapped():
            # Require an actual pending OS launch, not just the running event.
            # Search unmapped windows too. Openbox has not handled MapRequest.
            ids = await wait_for(lambda: query(env, "xdotool", "search", "--class", "^XCalc$"),
                                 "No XCalc client during the held launch")
            assert not visible(env, "XCalc") and stopped(wm)
            if place:
                assert ids.isdecimal(), "Expected one pending XCalc window"
            mark("unmapped_ms")
            return ids

        if early:
            ui.allowed_preview = [OPEN]
            await ui.transcript("Open Calculator", False)
            await ui.transcript("Open Calculator and", False)
        else:
            await ui.transcript(command, True)
        running = await ui.expect("action", action=OPEN, status="running", early=early)
        ident = running["id"]
        assert type(ident) is int and ident > 0
        ui.ids.add(ident)
        mark("running_ms")
        if early or separate:
            # No planner request or local completion is allowed until the
            # final question. The separate-turn variant will exercise the
            # ordinary SpeechStart/reset path with the launch still pending.
            ids = await unmapped()
            await ui.barrier()
            assert connections.empty()
        if early:
            mark("command_final_ms")
            await ui.transcript(command, True)
        if separate:
            mark("question_sent_ms")
            await ui.transcript(NEXT_QUESTION, True)
        await ui.expect("metric", label="Model start")
        async with question(connections, NEXT_QUESTION if separate else "explain gravity") as (reader, writer):
            mark("request_ms")
            if not separate and not early:
                ids = await unmapped()
            writer.write(HTTP + delta(FIRST))
            await writer.drain()
            await ui.expect("reply", text=FIRST, final=False)
            mark("first_reply_ms")
            if stop:
                await ui.send(type="stop")
                await ui.expect("mic", enabled=False)
                await ui.expect("action", id=ident, action=OPEN, status="cancelled", early=False)
                mark("cancelled_ms")
                # The provider never sent [DONE]. Stop must actually drop the
                # HTTP stream, not leave it running and mask the final answer.
                try:
                    assert await asyncio.wait_for(reader.read(1), 2) == b""
                except ConnectionResetError:
                    pass
            else:
                writer.write(delta(REST, final=True))
                await writer.drain()
                answer = await ui.expect("reply", text=FIRST + REST)
                if not answer["final"]:  # A panel refresh may flush a cumulative delta.
                    answer = await ui.expect("reply", text=FIRST + REST, final=True)
                assert not answer.get("interrupted")
                mark("final_reply_ms")
                if separate:
                    for key in ("request_ms", "first_reply_ms", "final_reply_ms"):
                        timings["question_to_" + key] = round(timings[key] - timings["question_sent_ms"], 2)
            # Panel rejects any extra model start, action or reply before the
            # heartbeat echo. The host cannot have verified activation yet.
            if scenario == "slow_launch":
                # Model a slow cold start past the old 350 ms geometry limit.
                # A premature failure or a replay fails the heartbeat barrier.
                await asyncio.sleep(0.45)
            await ui.barrier()
            assert stopped(wm) and not visible(env, "XCalc")
        if variant == "followup_late":
            # Answer a second, unrelated question before the old launch
            # can finish. Its later placement still belongs to turn one.
            await ui.transcript(FRESH_QUESTION, True)
            await ui.expect("metric", label="Model start")
            async with question(connections, FRESH_QUESTION, after_gravity=True) as (_, fresh):
                prefix, suffix = "A comet", " is an icy body orbiting the Sun."
                fresh.write(HTTP + delta(prefix))
                await fresh.drain()
                await ui.expect("reply", text=prefix, final=False)
                fresh.write(delta(suffix, final=True))
                await fresh.drain()
                answer = await ui.expect("reply", text=prefix + suffix)
                if not answer["final"]:
                    answer = await ui.expect("reply", text=prefix + suffix, final=True)
                assert not answer.get("interrupted")
            mark("unrelated_final_ms")
            await ui.barrier()
            assert stopped(wm) and not visible(env, "XCalc")
        if failure:
            # Wait for the real host verification deadline, not a presumed
            # delay. A failed launch consumes the placement permanently.
            await ui.expect("action", id=ident, action=OPEN, status="failed", early=False,
                            detail="Calculator launch requested, no active window verified yet")
            mark("failure_ms")
            await ui.barrier()
            assert stopped(wm) and not visible(env, "XCalc")
        if variant == "stop_followup":
            # The cancelled provider has already disconnected. Its partial
            # answer and launch must be absent from the new model request.
            await ui.transcript(FRESH_QUESTION, True)
            await ui.expect("metric", label="Model start")
            async with question(connections, FRESH_QUESTION) as (_, fresh):
                prefix, suffix = "A comet", " is an icy body orbiting the Sun."
                fresh.write(HTTP + delta(prefix))
                await fresh.drain()
                await ui.expect("reply", text=prefix, final=False)
                mark("fresh_first_ms")
                await ui.barrier()
                assert stopped(wm) and not visible(env, "XCalc")
                wm.send_signal(signal.SIGCONT)
                resumed = True
                mark("released_ms")
                # Keep this answer in flight until X11 has processed the
                # old launch. No late receipt may complete or cancel it.
                assert await active(env, "XCalc") == ids
                mark("late_window_ms")
                await ui.barrier()
                fresh.write(delta(suffix, final=True))
                await fresh.drain()
                answer = await ui.expect("reply", text=prefix + suffix)
                if not answer["final"]:
                    answer = await ui.expect("reply", text=prefix + suffix, final=True)
                assert not answer.get("interrupted")
                mark("fresh_final_ms")
    finally:
        if not resumed:
            wm.send_signal(signal.SIGCONT)
    if not resumed:
        mark("released_ms")
    if not stop and not failure:
        await ui.expect("action", id=ident, action=OPEN, status="done", early=early,
                        detail="Opened Calculator")
        mark("receipt_ms")
        assert timings["final_reply_ms"] <= timings["released_ms"] <= timings["receipt_ms"]
        if place:
            # receipt requires a new ID, running before done, no early flag
            # and no unsolicited intermediate event, including another Open.
            action, detail = LEFT
            assert await receipt(ui, action) == detail
            mark("placement_ms")
    # Stop cannot undo a MapRequest that has reached X11. A late window
    # must not cause another receipt, an answer or a second launch.
    original = await active(env, "XCalc")
    assert original in ids.splitlines()
    if place or stop:
        before = frame(env, original)
        timings["frame"] = before
    if place:
        aligned = all(abs(a - b) <= 24 for a, b in zip(before, LEFT_FRAME))
        assert aligned == (not stop and not failure), (scenario, before)
    await ui.barrier()
    if variant in ("followup", "followup_stop", "followup_late"):
        # The usual Describe below starts a new turn. Check what “it” means
        # first, after confirming that Calculator really moved left.
        assert connections.empty()
        if variant == "followup_stop":
            await ui.send(type="stop")
            await ui.expect("mic", enabled=False)
            await ui.barrier()
            mark("after_stop_ms")
        mark("followup_sent_ms")
        if variant == "followup":
            await ui.transcript(MOVE_RIGHT, True)
            detail = await receipt(ui, RIGHT)
            assert detail == "Placed Calculator Right"
            await completed(ui, detail)
            before = frame(env, original)
            assert all(abs(a - b) <= 24 for a, b in zip(before, RIGHT_FRAME)), before
        else:
            # Panel.refusal also rejects previews, Model start and actions.
            await ui.refusal(MOVE_RIGHT, "which app")
            assert frame(env, original) == before
        mark("followup_done_ms")
        assert connections.empty() and await active(env, "XCalc") == original
        timings["followup_frame"] = before
    await ui.transcript("What's open?", True)
    detail = await receipt(ui, DESCRIBE)  # Cross the serialized host lane.
    assert detail == "Supported windows [Calculator]. Foreground Calculator."
    await completed(ui, detail)
    assert await active(env, "XCalc") == original
    if place:
        # Cross the serialized host lane before checking for a late snap,
        # unreported extra launch or replacement of the original X11 client.
        assert query(env, "xdotool", "search", "--class", "^XCalc$") == original
        assert frame(env, original) == before
    return timings


async def trial(binary, scenario):
    connections = asyncio.Queue()
    server = await asyncio.start_server(lambda r, w: connections.put_nowait((r, w)), "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    with tempfile.TemporaryDirectory() as folder:
        async with server, managed_desktop(Path(folder).resolve()) as (env, wm):
            config = dict(env, RT_CHAT_BASE_URL=f"http://127.0.0.1:{port}/v1", RT_CHAT_MODEL=MODEL)
            async with child(config, binary, "--launcher", "--live", pipes=True) as helper:
                line = await asyncio.wait_for(helper.stdout.readline(), 6)
                match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
                assert match, "No private launcher URL"
                origin, token = (part.decode() for part in match.groups())
                async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                              open_timeout=3, close_timeout=1) as ws:
                    ui = Panel(ws)
                    await ui.send(type="auth", token=token)
                    await ui.expect("ready", live=True, limited=False, model=MODEL, agent=True,
                                    remote=False, voice=False, tts=False)
                    timings = await exercise(ui, connections, env, wm, scenario)
                helper.stdin.close()
                assert await asyncio.wait_for(helper.wait(), 5) == 0
            assert connections.empty(), "Unexpected additional planner request"
    print(json.dumps({"trial": scenario, **timings}), flush=True)
    return timings


async def main(binary):
    assert Path("/usr/bin/xcalc").is_file() and not Path("/usr/bin/gnome-calculator").exists(), \
        "Use a disposable XCalc-only test image"
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    untouched = None
    for scenario in ("finish", "stop", "next_turn", "early_same_turn", "early_next_turn", "slow_launch",
                     "place_finish", "place_early_same_turn", "place_next_turn",
                     "place_early_next_turn", "place_stop", "place_stop_followup", "place_failure",
                     "place_followup", "place_followup_stop", "place_followup_late"):
        timings = await asyncio.wait_for(trial(binary, scenario), 25)
        if scenario == "stop":
            # Identical Openbox and Xvfb setup, with no positioning request.
            untouched = timings["frame"]
        elif scenario in ("place_stop", "place_stop_followup", "place_failure"):
            assert untouched is not None
            assert all(abs(a - b) <= 24 for a, b in zip(timings["frame"], untouched)), \
                "Cancelled or failed placement changed the natural launch geometry"


if __name__ == "__main__":
    if not __debug__ or sys.platform != "linux":
        sys.exit("Use an isolated Linux host with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, nargs="?", default=Path("target/release/realtime-desktop"))
    asyncio.run(main(parser.parse_args().binary.resolve(strict=True)))
