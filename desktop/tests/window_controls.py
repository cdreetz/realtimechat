"""Local window inspection and approved AT-SPI activation on a private Xvfb.

Run python3 tests/window_controls.py [path/to/realtime-desktop] from desktop/.
Uses the visible_windows.py dependencies, python3-gi, gir1.2-gtk-3.0,
libglib2.0-bin, python3-pyatspi and at-spi2-core. No regular desktop or API.
"""
import asyncio
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
import re
import socket
import sys
import tempfile

import websockets

from awareness_live import child, completed, desktop, query, visible, wait_for
from desktop_awareness import speculate
from visible_windows import foreground, Windows, XMESSAGE


OWNER = "Widgetlab"
LABEL = "Jade Lantern"
PRIVATE = "UnlistedPrivateContent"
INSPECT = {"kind": "inspect_window", "target": "window 1"}
PRESS = {"kind": "press_control", "number": 1}
ROW = {"number": 1, "role": "button", "label": LABEL}
TOGGLE = PRIVATE + " Sync"
CHECKBOX = PRIVATE + " Connect"
DUPLICATE = PRIVATE + " Remove"


def gtk_fixture():
    assert os.environ.get("RT_PRIVATE_GTK_TEST") == "1"
    import gi
    gi.require_version("Gtk", "3.0")
    from gi.repository import GLib, Gtk

    window = Gtk.Window(title=PRIVATE)
    window.set_default_size(420, 250)
    window.set_wmclass(PRIVATE, OWNER)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
    window.add(box)
    entry = Gtk.Entry()
    entry.set_visibility(False)
    entry.set_text(PRIVATE)
    box.add(entry)
    box.add(Gtk.Button(label=PRIVATE + "@example.org"))

    def clicked(_):
        with (Path.home() / "clicks").open("a") as log:
            print(os.getpid(), file=log)

    # These are enabled, visible and accessible. Neither their labels nor
    # actionable numbers should appear in the panel or planner request.
    for widget in (Gtk.ToggleButton(label=TOGGLE), Gtk.CheckButton(label=CHECKBOX),
                   Gtk.Button(label=DUPLICATE), Gtk.Button(label=DUPLICATE)):
        if isinstance(widget, Gtk.ToggleButton):
            widget.set_active(True)
        widget.get_accessible().set_name(widget.get_label())
        widget.connect("clicked", clicked)
        box.add(widget)

    def fresh():
        button = Gtk.Button(label=LABEL)
        button.get_accessible().set_name(LABEL)
        button.connect("clicked", clicked)
        box.add(button)
        button.show_all()
        return button

    button = fresh()
    sibling = None

    def mapped():
        if not (button.get_mapped() and button.get_allocated_width() > 1
                and button.get_allocated_height() > 1):
            return GLib.SOURCE_CONTINUE
        print("ready", flush=True)
        return GLib.SOURCE_REMOVE

    def receive(_stream, _condition):
        nonlocal button, sibling
        line = sys.stdin.readline().strip()
        if not line:
            Gtk.main_quit()
            return False
        if line == "replace":
            button.destroy()
            button = fresh()  # Same owner, window, role and label, different object.
        elif line == "rename":
            button.set_label("Changed control")
            button.get_accessible().set_name("Changed control")
        elif line == "restore":
            button.set_label(LABEL)
            button.get_accessible().set_name(LABEL)
        elif line == "duplicate":
            sibling = Gtk.Window(title=PRIVATE)
            sibling.set_wmclass(PRIVATE, OWNER)
            extra = Gtk.Button(label=LABEL)
            extra.connect("clicked", clicked)
            sibling.add(extra)
            sibling.show_all()
        elif line == "close-duplicate":
            sibling.destroy()
            sibling = None
        else:
            raise AssertionError("Unknown fixture operation")
        GLib.timeout_add(10, mapped)
        return True

    GLib.io_add_watch(0, GLib.IO_IN | GLib.IO_HUP, receive)
    window.show_all()
    Gtk.main()


async def accessible_button(env):
    # Probe from a fresh independent accessibility client. The test never
    # retries an actual host inspection, approval or activation.
    probe = f"""
import pyatspi as a
def showing(x):
    if x.getRole() not in (a.ROLE_PUSH_BUTTON, a.ROLE_TOGGLE_BUTTON, a.ROLE_CHECK_BOX):
        return False
    state = x.getState()
    return (all(state.contains(flag) for flag in (a.STATE_SHOWING, a.STATE_ENABLED, a.STATE_SENSITIVE))
            and x.queryAction().getName(0) in ("click", "press", "activate", "toggle"))
buttons = [x for app in a.Registry.getDesktop(0) for x in a.findAllDescendants(app, showing)]
def count(role, name, checked=False):
    return sum(x.getRole() == role and x.name == name and
               (not checked or x.getState().contains(a.STATE_CHECKED)) for x in buttons)
print(count(a.ROLE_PUSH_BUTTON, {LABEL!r}), count(a.ROLE_PUSH_BUTTON, {DUPLICATE!r}),
      count(a.ROLE_TOGGLE_BUTTON, {TOGGLE!r}, True), count(a.ROLE_CHECK_BOX, {CHECKBOX!r}, True))
"""
    await wait_for(lambda: query(env, "/usr/bin/python3", "-c", probe) == "1 2 1 1",
                   "Expected one unique button, two duplicates and two checked controls")


@asynccontextmanager
async def fixture(env):
    cfg = dict(env, GDK_BACKEND="x11", RT_PRIVATE_GTK_TEST="1", GTK_MODULES="atk-bridge")
    async with child(cfg, "/usr/bin/python3", Path(__file__).resolve(), "--gtk", pipes=True) as app:
        window = await foreground(env, OWNER)
        assert int(query(env, "xdotool", "getwindowpid", window)) == app.pid
        await accessible_button(env)
        yield app


async def change(app, instruction):
    app.stdin.write((instruction + "\n").encode())
    await app.stdin.drain()
    assert await asyncio.wait_for(app.stdout.readline(), 2) == b"ready\n"


class CheckedWire:
    def __init__(self, ws):
        self.ws = ws
        self.send = ws.send

    async def recv(self):
        raw = await self.ws.recv()
        assert isinstance(raw, str)
        assert PRIVATE not in raw and "/org/a11y/" not in raw
        assert not re.search(r'"(pid|handle|xid|window_id|path|identity)"\s*:', raw)
        if LABEL in raw:
            event = json.loads(raw)
            assert (event["action"], event["status"]) in ((INSPECT, "done"), (PRESS, "approval"))
        return raw


class Controls(Windows):
    async def begin(self, words, action, status):
        await self.transcript(words, False)
        await self.barrier()
        await self.transcript(words, True)
        first = await self.expect("action", action=action, status=status, early=False)
        assert first["id"] not in self.ids
        self.ids.add(first["id"])
        return first

    async def inspect(self):
        await self.inventory(OWNER)
        first = await self.begin("Inspect window one", INSPECT, "running")
        done = await self.expect("action", action=INSPECT, id=first["id"], status="done", early=False)
        assert done["controls"] == [ROW] and done["owner"] == OWNER
        assert "control" in done["detail"].lower()
        await completed(self, done["detail"])

    async def consent(self):
        approval = await self.begin("Click control one", PRESS, "approval")
        assert approval["detail"] == f"{OWNER} · button “{LABEL}”"
        assert 0 < approval["remaining_ms"] <= 45000
        await self.barrier()
        return approval["id"]

    async def invalid(self):
        failed = await self.begin("Click control one", PRESS, "failed")
        assert failed["detail"] == "Inspect the window first to get current control numbers."
        await completed(self, failed["detail"])

    async def decide(self, number, status):
        allow = status != "cancelled"
        await self.send(type="approve", id=number, allow=allow)
        if allow:
            await self.expect("action", action=PRESS, id=number, status="running", early=False)
        result = await self.expect("action", action=PRESS, id=number, status=status, early=False)
        if status == "done":
            assert result["detail"] == f"Activated a button in {OWNER}."
        await completed(self, result["detail"])

    async def replay(self, number):
        await self.send(type="approve", id=number, allow=True)
        await self.barrier()


async def exercise(env, ui):
    log = Path(env["HOME"]) / "clicks"
    async with fixture(env) as app:
        await ui.inspect()
        declined = await ui.consent()
        await ui.decide(declined, "cancelled")
        await ui.invalid()
        await ui.inspect()
        stopped = await ui.consent()
        await ui.send(type="stop")
        await ui.expect("mic", enabled=False)
        await ui.expect("action", action=PRESS, id=stopped, status="cancelled")
        await ui.replay(stopped)
        await ui.invalid()
        for mutation in ("rename", "replace"):
            await ui.inspect()
            pending = await ui.consent()
            await change(app, mutation)
            if mutation == "replace":
                await accessible_button(env)
            await ui.decide(pending, "failed")
            await ui.invalid()
            if mutation == "rename":
                await change(app, "restore")
        # Another top-level window in the same PID invalidates the
        # approval and also makes a fresh AT-SPI inspection ambiguous.
        await ui.inspect()
        pending = await ui.consent()
        await change(app, "duplicate")
        await wait_for(lambda: len(visible(env, OWNER).splitlines()) == 2, "Missing sibling window")
        await ui.decide(pending, "failed")
        await ui.inventory(OWNER, OWNER)
        first = await ui.begin("Inspect window one", INSPECT, "running")
        refused = await ui.expect("action", action=INSPECT, id=first["id"], status="failed")
        assert "controls" not in refused and "owner" not in refused
        await completed(ui, refused["detail"])
        await change(app, "close-duplicate")
        await foreground(env, OWNER)
        await accessible_button(env)
        await ui.inspect()
        stale = await ui.consent()
        assert not log.exists()

    async with fixture(env) as replacement:
        assert replacement.pid != app.pid
        await ui.decide(stale, "failed")
        await ui.invalid()
        await ui.inspect()
        accepted = await ui.consent()
        await ui.replay(declined)
        await ui.replay(stopped)
        assert not log.exists(), "Activation before current consent"
        # Selecting Allow often focuses another window. The chosen control
        # remains in the one verified frame of its own process.
        async with child(env, *XMESSAGE):
            other = await foreground(env, "Xmessage")
            await ui.decide(accepted, "done")
            await wait_for(lambda: log.exists() and log.read_text(), "No GTK activation")
            assert query(env, "xdotool", "getactivewindow") == other
            await ui.replay(accepted)
            await ui.invalid()
        assert log.read_text().splitlines() == [str(replacement.pid)]


async def main(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with tempfile.TemporaryDirectory() as folder, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        async with desktop(Path(folder).resolve()) as env:
            env.update(GSETTINGS_BACKEND="keyfile", XDG_CONFIG_HOME=str(Path(folder) / "config"))
            query(env, "gsettings", "set", "org.gnome.desktop.interface", "toolkit-accessibility", "true")
            cfg = dict(env, RT_CHAT_BASE_URL=f"http://127.0.0.1:{sock.getsockname()[1]}/v1",
                       RT_CHAT_MODEL="offline-fixture")
            async with child(cfg, binary, "--launcher", "--live", pipes=True) as helper:
                line = await asyncio.wait_for(helper.stdout.readline(), 6)
                match = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
                assert match, "No private launcher URL"
                origin, token = (s.decode() for s in match.groups())
                async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                              open_timeout=3, close_timeout=1) as ws:
                    ui = Controls(CheckedWire(ws))
                    await ui.send(type="auth", token=token)
                    await ui.expect("ready", live=True, remote=False, voice=False, tts=False,
                                    model="offline-fixture", agent=True)
                    await exercise(env, ui)
                    connections = asyncio.Queue()
                    async with await asyncio.start_server(
                            lambda r, w: connections.put_nowait((r, w)), sock=sock):
                        await speculate(ui, connections, private_terms=(
                            OWNER.lower(), PRIVATE.lower(), LABEL.lower(), "click control", "inspect window"))
                        assert connections.empty()
                helper.stdin.close()
                assert await asyncio.wait_for(helper.wait(), 5) == 0


if __name__ == "__main__":
    if not __debug__ or sys.platform != "linux" or len(sys.argv) > 2:
        sys.exit("Use a disposable Linux host with assertions enabled and at most one helper path.")
    if sys.argv[1:] == ["--gtk"]:
        gtk_fixture()
    else:
        target = sys.argv[1] if len(sys.argv) == 2 else "target/release/realtime-desktop"
        asyncio.run(asyncio.wait_for(main(Path(target).resolve(strict=True)), 40))
        print("Private GTK inspection, consent, stale control, process replacement and single activation passed.")
