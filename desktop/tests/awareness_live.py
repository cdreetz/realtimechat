"""Live visibility on a disposable Linux desktop owned by this process.

From desktop/ run python3 tests/awareness_live.py [--corners] [path/to/realtime-desktop].
Requires xvfb-run, xauth, dbus-run-session, openbox, xprop, xwininfo, xdotool, xcalc
and Mousepad. The caller's desktop, credentials and session bus are ignored.
"""
import argparse
import asyncio
from contextlib import asynccontextmanager, nullcontext
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile

import websockets

from desktop_awareness import DESCRIBE, DESKTOP, Panel


@asynccontextmanager
async def child(env, *args, pipes=False):
    # Only manage process groups that this test creates. Never signal a PID
    # obtained from a window property.
    stream = asyncio.subprocess.PIPE if pipes else asyncio.subprocess.DEVNULL
    proc = await asyncio.create_subprocess_exec(
        *args, cwd=env["HOME"], env=env, start_new_session=True, stdin=stream,
        stdout=stream, stderr=asyncio.subprocess.DEVNULL)
    try:
        yield proc
    finally:
        if proc.returncode is None:
            if pipes:
                proc.stdin.close()
            else:
                proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), 4)
            except asyncio.TimeoutError:
                os.killpg(proc.pid, signal.SIGKILL)
                await proc.wait()
                raise


def query(env, *args):
    result = subprocess.run(args, env=env, cwd=env["HOME"], capture_output=True,
                            stdin=subprocess.DEVNULL, text=True, timeout=2)
    return result.stdout.strip() if result.returncode == 0 else ""


async def wait_for(check, reason):
    for _ in range(100):
        result = check()
        if result:
            return result
        await asyncio.sleep(0.03)
    raise AssertionError(reason)


@asynccontextmanager
async def managed_desktop(home):
    runtime = home / "run"
    runtime.mkdir(mode=0o700)
    auth = home / ".Xauthority"
    auth.touch(mode=0o600)
    env = dict(HOME=str(home), PATH="/usr/bin:/bin", LANG="C.UTF-8", XDG_SESSION_TYPE="x11",
               XDG_RUNTIME_DIR=str(runtime), XAUTHORITY=str(auth))
    # No entry point accepts a DISPLAY. Only the private Xvfb child can
    # supply it, after successfully creating a fresh X server and cookie.
    async with child(env, "/usr/bin/xvfb-run", "-a", "-f", str(auth), "-s",
                     "-screen 0 1440x900x24 -nolisten tcp", "/usr/bin/dbus-run-session", "--",
                     "/bin/sh", "-ec", 'printf "%s\n" "$DISPLAY" "$DBUS_SESSION_BUS_ADDRESS"; cat >/dev/null',
                     pipes=True) as server:
        display = (await asyncio.wait_for(server.stdout.readline(), 6)).decode().strip()
        bus = (await asyncio.wait_for(server.stdout.readline(), 3)).decode().strip()
        assert re.fullmatch(r":[0-9]+", display) and auth.stat().st_size > 0
        assert bus.startswith("unix:") and server.returncode is None
        env.update(DISPLAY=display, DBUS_SESSION_BUS_ADDRESS=bus)
        async with child(env, "/usr/bin/openbox") as wm:
            await wait_for(lambda: "WINDOW" in query(env, "xprop", "-root", "_NET_CLIENT_LIST_STACKING"),
                           "No Openbox stacking list")
            assert server.returncode is None and wm.returncode is None
            yield env, wm


@asynccontextmanager
async def desktop(home):
    async with managed_desktop(home) as (env, _):
        yield env


def visible(env, name):
    return query(env, "xdotool", "search", "--onlyvisible", "--class", f"^{name}$")


async def active(env, name):
    def check():
        window = visible(env, name)
        return window if window.isdecimal() and query(env, "xdotool", "getactivewindow") == window else None
    return await wait_for(check, f"Expected one active {name} window")


async def receipt(ui, action):
    start = await ui.expect("action", action=action, status="running", early=False)
    ident = start["id"]
    assert type(ident) is int and ident not in ui.ids
    ui.ids.add(ident)
    done = await ui.expect("action", action=action, id=ident, status="done", early=False)
    return done["detail"]


async def completed(ui, reply):
    await ui.expect("reply", final=False, text=reply)
    await ui.expect("reply", final=True, text=reply)
    await ui.barrier()


async def describe(ui, foreground, expected):
    await ui.transcript(DESKTOP, True)
    details = await receipt(ui, {"kind": "list_windows"})
    # Require the exact visible app classes and focus, excluding the
    # synthetic window title and any helper identifiers.
    classes = {"Calculator": "XCalc", "Notes": "Mousepad"}
    ordered = [foreground] + [app for app in expected if app != foreground]
    assert details == " · ".join(f"{i}. {classes[name]}" + (" (focused)" if i == 1 else "")
                                 for i, name in enumerate(ordered, 1)), details
    await completed(ui, "I can list visible windows and check focus. I can’t see screen contents unless you approve a screenshot. " +
                    details + " Say “Inspect window one” to check available controls.")
    await ui.transcript("What's open?", True)
    detail = await receipt(ui, DESCRIBE)
    # Match the entire receipt, so a title, contents or even another
    # supported window cannot leak into what the assistant says.
    match = re.fullmatch(r"Supported windows \[([A-Za-z, ]+)\]\. Foreground ([A-Za-z]+)\.", detail)
    assert match and match[2] == foreground
    assert sorted(match[1].split(", ")) == sorted(expected)
    await completed(ui, detail)


async def command(ui, text, *steps):
    await ui.transcript(text, True)
    for action, expected in steps:
        assert await receipt(ui, action) == expected
    await completed(ui, steps[-1][1])


def frame(env, window):
    # Measure client coordinates independently, then restore Openbox's
    # borders to compare outer edges against the 1440 × 900 Xvfb screen.
    info = query(env, "xwininfo", "-id", window)
    fields = ("Absolute upper-left X", "Absolute upper-left Y", "Width", "Height")
    x, y, w, h = (int(re.search(rf"(?m)^\s*{name}:\s*(-?\d+)", info)[1]) for name in fields)
    borders = query(env, "xprop", "-id", window, "_NET_FRAME_EXTENTS")
    left, right, top, bottom = map(int, borders.split("=", 1)[1].split(","))
    return x - left, y - top, w + left + right, h + top + bottom


async def placement(env, original, target):
    assert await active(env, "XCalc") == original
    actual = frame(env, original)
    assert all(abs(a - b) <= 24 for a, b in zip(actual, target)), (actual, target)
    print("Observed Calculator outer frame", actual, flush=True)


OPEN = {"kind": "open_app", "app": "calculator"}
LEFT = ({"kind": "snap_window", "app": "calculator", "layout": "left"}, "Placed Calculator Left")
TOP_RIGHT = ({"kind": "snap_window", "app": "calculator", "layout": "top_right"},
             "Placed Calculator TopRight")


async def failed_focus(ui, env, wm):
    # Only suspend the Openbox child of this private display. XCalc starts,
    # but cannot become active before the host's verification deadline.
    wm.send_signal(signal.SIGSTOP)
    try:
        await ui.transcript("Open the calculator.", True)
        start = await ui.expect("action", action=OPEN, status="running", early=False)
        failed = await ui.expect("action", action=OPEN, id=start["id"], status="failed",
                                 early=False, detail="Calculator launch requested, no active window verified yet")
        await completed(ui, failed["detail"])
    finally:
        wm.send_signal(signal.SIGCONT)
    original = await active(env, "XCalc")
    before = frame(env, original)
    # The target appeared late. A failed receipt must never authorize an
    # implicit move or send the follow-up to a planner.
    await ui.transcript("Move it to the top right.", False)
    await ui.transcript("Move it to the top right.", True)
    await completed(ui, "I couldn’t confirm Calculator. Which app should I move? "
                        "If it’s visible, say “Move Calculator to the top right.”")
    assert frame(env, original) == before and await active(env, "XCalc") == original
    await command(ui, "Move Calculator to the top right.", TOP_RIGHT)
    await placement(env, original, (720, 0, 720, 450))
    print(f'Focus failure at {failed["ms"]} ms. Local clarification and explicit recovery passed.')


async def exercise(binary, env, planner, corners, delayed_wm=None):
    starter = nullcontext() if corners else child(env, "/usr/bin/xcalc", "-title", "Synthetic private title")
    async with starter as calc:
        if corners:
            assert not Path("/usr/bin/gnome-calculator").exists(), "Use an xcalc-only test image"
            assert not visible(env, "XCalc")
        else:
            original = await active(env, "XCalc")
            assert calc.returncode is None
        assert not visible(env, "Mousepad")
        config = dict(env, RT_CHAT_BASE_URL=planner, RT_CHAT_MODEL="offline-fixture")
        async with child(config, binary, "--launcher", "--live", pipes=True) as helper:
            line = await asyncio.wait_for(helper.stdout.readline(), 6)
            match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
            assert match, "No private launcher URL"
            origin, token = (s.decode() for s in match.groups())
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=3, close_timeout=1) as ws:
                ui = Panel(ws)
                await ui.send(type="auth", token=token)
                await ui.expect("ready", live=True, agent=True, model="offline-fixture",
                                voice=False, tts=False, remote=False)
                if delayed_wm is not None:
                    await failed_focus(ui, env, delayed_wm)
                    return
                if corners:
                    await command(ui, "Open the calculator.", (OPEN, "Opened Calculator"))
                    original = await active(env, "XCalc")
                    await command(ui, "Move it to the top right.", TOP_RIGHT)
                    await placement(env, original, (720, 0, 720, 450))
                    await command(ui, "Move it left.", LEFT)
                    await placement(env, original, (0, 0, 720, 900))
                await describe(ui, "Calculator", ["Calculator"])
                await command(ui, "Open Notes", ({"kind": "open_app", "app": "notes"}, "Opened Notes"))
                notes = await active(env, "Mousepad")
                assert notes != original and visible(env, "XCalc") == original
                pid = query(env, "xdotool", "getwindowpid", notes)
                assert pid.isdecimal() and Path(f"/proc/{pid}/exe").samefile("/usr/bin/mousepad")
                await describe(ui, "Notes", ["Calculator", "Notes"])
                if corners:
                    # Move it out of the left half independently, leaving
                    # Notes as the previous app for the next spoken command.
                    query(env, "xdotool", "windowmove", original, "360", "0")
                    await wait_for(lambda: frame(env, original)[0] > 300, "Could not reset position")
                    await command(ui, "Open Calculator and move it left", (OPEN, "Focused Calculator"), LEFT)
                    await placement(env, original, (0, 0, 720, 900))
                    await describe(ui, "Calculator", ["Calculator", "Notes"])
                else:
                    # An external change is absent from helper history. A cached
                    # snapshot or a guess from the last command must fail here.
                    calc.terminate()
                    await asyncio.wait_for(calc.wait(), 3)
                    await wait_for(lambda: not visible(env, "XCalc"), "Calculator remained visible")
                    assert await active(env, "Mousepad") == notes
                    await describe(ui, "Notes", ["Notes"])
            helper.stdin.close()
            assert await asyncio.wait_for(helper.wait(), 5) == 0


async def main(binary, corners, delayed):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with tempfile.TemporaryDirectory() as folder, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))  # No listening model. Panel rejects even a Model start metric.
        async with managed_desktop(Path(folder).resolve()) as (env, wm):
            await exercise(binary, env, f"http://127.0.0.1:{sock.getsockname()[1]}/v1",
                           corners or delayed, wm if delayed else None)


if __name__ == "__main__":
    if not __debug__ or sys.platform != "linux":
        sys.exit("Use a disposable Linux host with assertions enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path, nargs="?", default="target/release/realtime-desktop")
    parser.add_argument("--corners", action="store_true", help="Check follow-up placement and actual X11 geometry")
    parser.add_argument("--delayed-focus", action="store_true", help="Withhold focus, check refusal and recover by name")
    args = parser.parse_args()
    asyncio.run(asyncio.wait_for(main(args.binary.resolve(strict=True), args.corners, args.delayed_focus), 35))
    if not args.delayed_focus:
        print("Private live Xvfb passed. Three desktop checks with verified windows and focus.")
