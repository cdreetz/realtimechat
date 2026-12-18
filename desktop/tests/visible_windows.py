"""Exercise the real helper on a private Xvfb desktop, without providers.

Run python3 tests/visible_windows.py [path/to/realtime-desktop] from desktop/.
Uses the Debian X11 test tools in awareness_live.py plus xmessage and xeyes.
Two real XCalc clients exercise named-window receipt identity independently
of the numbered visible-window list.
"""
import asyncio
import os
from pathlib import Path
import re
import socket
from statistics import median
import sys
import tempfile
from time import perf_counter_ns

import websockets

from awareness_live import LEFT, OPEN, TOP_RIGHT, active, child, completed, desktop, frame, query, visible, wait_for
from desktop_awareness import Panel, speculate


PRIVATE = "UnlistedPrivateTitle"
XMESSAGE = ("/usr/bin/xmessage", "-title", PRIVATE, "-name", PRIVATE, "Fixture")
STALE = "That window is no longer available. Say list my windows to refresh."
MISSING = "No matching visible window. Say list my windows to see available apps."
AMBIGUOUS = "More than one window matches. Say list my windows, then choose a number."
NEED_LIST = "Say list my windows first."
CHANGED = "I couldn’t verify the same window. Say “List my windows” and choose a window number."
XCALC = ("/usr/bin/xcalc", "-title", PRIVATE)
RIGHT = {"kind": "snap_window", "app": "calculator", "layout": "right"}


class Windows(Panel):
    def __init__(self, ws):
        super().__init__(ws)
        self.timings = {}

    async def step(self, text, action, detail, *, failed=False, partial=False):
        if partial:
            await self.transcript(text, False)
            await self.barrier()
        sent = perf_counter_ns()
        await self.transcript(text, True)
        start = await self.expect("action", status="running", action=action, early=False)
        ident = start["id"]
        assert type(ident) is int and ident not in self.ids
        self.ids.add(ident)
        result = await self.expect("action", id=ident, action=action, early=False,
                                   status="failed" if failed else "done")
        elapsed_ms = (perf_counter_ns() - sent) / 1e6
        assert PRIVATE not in str(result)
        assert result["detail"] == detail, (text, result["detail"])
        if not failed:
            self.timings.setdefault(action["kind"], []).append(elapsed_ms)
        await completed(self, detail)
        return result

    async def inventory(self, *owners):
        rows = [{"number": i, "owner": owner, "focused": i == 1}
                for i, owner in enumerate(owners, 1)]
        detail = " · ".join(f"{r['number']}. {r['owner']}" + (" (focused)" if r["focused"] else "")
                            for r in rows)
        result = await self.step("List my windows", {"kind": "list_windows"},
                                 detail or "No visible app windows found.", partial=True)
        assert result["windows"] == rows

    async def focus(self, target, failure=None):
        await self.step("Focus " + target, {"kind": "focus_window", "target": target.lower()},
                        failure or "Focused Xmessage.", failed=bool(failure), partial=True)

    async def place(self, target, side, failure=None):
        where = "to the top right" if side == "top_right" else "left"
        await self.step(f"Move {target} {where}",
                        {"kind": "place_window", "target": target.lower(), "layout": side},
                        failure or f"Moved Xmessage to the {side.replace('_', ' ')}.",
                        failed=bool(failure), partial=True)

    async def minimize(self, number, failure=None):
        word = {1: "one", 2: "two"}[number]
        return await self.step(f"Minimize window {word}.",
                               {"kind": "minimize_window", "target": f"window {number}"},
                               failure or "Minimized Xmessage.", failed=bool(failure), partial=True)


async def activate(env, window):
    query(env, "xdotool", "windowactivate", window)
    await wait_for(lambda: query(env, "xdotool", "getactivewindow") == window, "Focus did not change")


async def foreground(env, name, exclude=None):
    # Set focus explicitly so these initial conditions do not depend on
    # window manager policy or the previous activation time.
    def mapped():
        ids = set(visible(env, name).splitlines()) - {exclude}
        return next(iter(ids)) if len(ids) == 1 else None
    window = await wait_for(mapped, f"Could not identify the new {name} window")
    await activate(env, window)
    return window


def placement(env, window, target):
    actual = frame(env, window)
    assert all(abs(a - b) <= 24 for a, b in zip(actual, target)), (actual, target)


async def tracked_calculator(env, ui):
    assert not visible(env, "XCalc")
    async with child(env, *XCALC):
        original = await foreground(env, "XCalc")
        await ui.step("Open Calculator.", OPEN, "Focused Calculator")
        async with child(env, *XCALC) as sibling:
            other = await foreground(env, "XCalc", original)
            before = frame(env, other)
            # A same-class sibling won focus after the launch receipt. A
            # fresh lookup by app would move it instead of the original.
            await ui.step("Move it left.", *LEFT)
            placement(env, original, (0, 0, 720, 900))
            assert frame(env, other) == before

            # Naming the app explicitly selects the current target afresh.
            # A second pronoun must follow that successful placement.
            await activate(env, other)
            await ui.step("Move Calculator to the right.", RIGHT, "Placed Calculator Right")
            placement(env, other, (720, 0, 720, 900))
            await activate(env, original)
            await ui.step("Move it to the top right.", *TOP_RIGHT)
            placement(env, other, (720, 0, 720, 450))
            placement(env, original, (0, 0, 720, 900))

        await wait_for(lambda: visible(env, "XCalc") == original, "Sibling remained visible")
        async with child(env, *XCALC) as replacement:
            assert replacement.pid != sibling.pid
            new = await foreground(env, "XCalc", original)
            before = frame(env, new)
            # Replacement has identical WM_CLASS and title. Xvfb can even
            # reuse the old XID. Neither surviving client owns that receipt.
            await ui.step("Move it to the right.", RIGHT, CHANGED, failed=True)
            assert frame(env, new) == before
            placement(env, original, (0, 0, 720, 900))
    await wait_for(lambda: not visible(env, "XCalc"), "Calculator did not close")


def window_state(env, window):
    # An absent window or a client moved off the current desktop is not
    # proof of minimization. Independently check ICCCM and map visibility.
    state = query(env, "xprop", "-id", window, "WM_STATE")
    match = re.search(r"(?im)^\s*window state:\s*(Normal|Iconic)\s*$", state)
    assert match, "No ICCCM window state"
    return match[1].lower()


async def minimize_numbered(env, ui):
    async with child(env, "/usr/bin/xeyes", "-xrm", "*input: true", "-title", PRIVATE):
        eyes = await foreground(env, "XEyes")
        eyes_frame = frame(env, eyes)
        async with child(env, *XMESSAGE) as original:
            await foreground(env, "Xmessage")
            await activate(env, eyes)
            await ui.inventory("XEyes", "Xmessage")
        await wait_for(lambda: not visible(env, "Xmessage"), "Old window remained visible")

        async with child(env, *XMESSAGE) as replacement:
            assert replacement.pid != original.pid
            target = await foreground(env, "Xmessage")
            before = frame(env, target)
            await activate(env, eyes)
            # Same title, class and number. The old list must not be
            # rebound to the new client even if Xvfb reused the XID.
            await ui.minimize(2, STALE)
            assert visible(env, "Xmessage") == target and frame(env, target) == before
            assert window_state(env, target) == "normal"
            await ui.inventory("XEyes", "Xmessage")
            await ui.focus("window 2")
            assert await active(env, "Xmessage") == target
            # The target is now first in stacking order. Keep its old
            # number and retire the entire list after a verified receipt.
            await ui.minimize(2)
            assert replacement.returncode is None
            assert window_state(env, target) == "iconic" and not visible(env, "Xmessage")
            assert await active(env, "XEyes") == eyes
            await ui.minimize(1, NEED_LIST)
            assert visible(env, "XEyes") == eyes and frame(env, eyes) == eyes_frame
            assert window_state(env, eyes) == "normal"
            assert window_state(env, target) == "iconic"
            await ui.inventory("XEyes")
    await wait_for(lambda: not visible(env, "XEyes"), "Minimize fixture did not close")


async def exercise(env, ui):
    await ui.inventory()
    await ui.focus("Xmessage", MISSING)
    assert not visible(env, "Xmessage"), "Focusing a missing window launched an app"
    async with child(env, *XMESSAGE):
        first = await foreground(env, "Xmessage")
        assert PRIVATE in query(env, "xprop", "-id", first, "WM_CLASS")
        async with child(env, "/usr/bin/xeyes", "-xrm", "*input: true", "-title", PRIVATE):
            eyes = await foreground(env, "XEyes")
            eyes_frame = frame(env, eyes)
            await ui.inventory("XEyes", "Xmessage")
            await ui.focus("Xmessage")
            assert await active(env, "Xmessage") == first
            await ui.place("Xmessage", "top_right")
            placement(env, first, (720, 0, 720, 450))

            # The second listed window becomes the first in stacking order.
            # The number must stay bound to the window the user was shown.
            await activate(env, eyes)
            await ui.inventory("XEyes", "Xmessage")
            await activate(env, first)
            await ui.place("window 2", "left")
            placement(env, first, (0, 0, 720, 900))
            assert frame(env, eyes) == eyes_frame
            await ui.place("it", "top_right")
            placement(env, first, (720, 0, 720, 450))
            await ui.inventory("Xmessage", "XEyes")
            await ui.send(type="stop")
            await ui.expect("mic", enabled=False)
            await ui.barrier()
            await ui.place("window 1", "left", NEED_LIST)
            placement(env, first, (720, 0, 720, 450))

            async with child(env, *XMESSAGE) as second:
                duplicate = await foreground(env, "Xmessage", first)
                original_frame = frame(env, duplicate)
                await ui.place("Xmessage", "left", AMBIGUOUS)
                assert frame(env, duplicate) == original_frame
                placement(env, first, (720, 0, 720, 450))
                await ui.inventory("Xmessage", "Xmessage", "XEyes")
                await activate(env, eyes)
                await ui.focus("window 1")
                assert query(env, "xdotool", "getactivewindow") == duplicate
                await ui.inventory("Xmessage", "XEyes", "Xmessage")

            # Even if the X server recycles the same XID, a new process
            # with an identical WM_CLASS and title cannot claim the reference.
            async with child(env, *XMESSAGE) as replacement:
                assert replacement.pid != second.pid
                new = await foreground(env, "Xmessage", first)
                before = frame(env, new)
                await ui.place("window 1", "left", STALE)
                assert frame(env, new) == before
                placement(env, first, (720, 0, 720, 450))
            await activate(env, first)
            await ui.inventory("Xmessage", "XEyes")
            query(env, "xdotool", "set_desktop_for_window", first, "1")
            await wait_for(lambda: not visible(env, "Xmessage"), "Expected Xmessage on another desktop")
            await activate(env, eyes)
            await ui.focus("window 1", STALE)
            await ui.inventory("XEyes")
            await ui.focus("Xmessage", MISSING)
            assert await active(env, "XEyes") == eyes and frame(env, eyes) == eyes_frame


async def main(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with tempfile.TemporaryDirectory() as folder, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        async with desktop(Path(folder).resolve()) as env:
            config = dict(env, RT_CHAT_BASE_URL=f"http://127.0.0.1:{sock.getsockname()[1]}/v1",
                          RT_CHAT_MODEL="offline-fixture")
            async with child(config, binary, "--launcher", "--live", pipes=True) as helper:
                line = await asyncio.wait_for(helper.stdout.readline(), 6)
                match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
                assert match, "No private launcher URL"
                origin, token = (s.decode() for s in match.groups())
                async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                              open_timeout=3, close_timeout=1) as ws:
                    ui = Windows(ws)
                    await ui.send(type="auth", token=token)
                    await ui.expect("ready", live=True, remote=False, voice=False, tts=False,
                                    model="offline-fixture", agent=True)
                    await tracked_calculator(env, ui)
                    await minimize_numbered(env, ui)
                    await exercise(env, ui)
                    # Capture the very next planner request in a loopback
                    # fixture. Neither live results nor private commands
                    # should reappear as conversational history.
                    connections = asyncio.Queue()
                    async with await asyncio.start_server(
                            lambda r, w: connections.put_nowait((r, w)), sock=sock):
                        await speculate(ui, connections, private_terms=(
                            "xmessage", "xeyes", "list my windows", "focus window 1",
                            "move window 2", "move calculator", "move it", "placed calculator",
                            "minimize window", "minimized", "say list my windows first",
                            "verify the same window", PRIVATE.lower()))
                        assert connections.empty()
                helper.stdin.close()
                assert await asyncio.wait_for(helper.wait(), 5) == 0
                for kind, times in sorted(ui.timings.items()):
                    print(f"Xvfb final send to successful receipt {kind} n={len(times)} "
                          f"median={median(times):.2f}ms max={max(times):.2f}ms")


if __name__ == "__main__":
    if not __debug__ or sys.platform != "linux" or len(sys.argv) > 2:
        sys.exit("Use a disposable Linux host with assertions enabled and at most one helper path.")
    target = sys.argv[1] if len(sys.argv) == 2 else "target/release/realtime-desktop"
    asyncio.run(asyncio.wait_for(main(Path(target).resolve(strict=True)), 35))
    print("Private Xvfb windows passed. Focus, placement, minimization, Stop and stale targets verified.")
