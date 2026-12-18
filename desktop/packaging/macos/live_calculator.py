"""Manual installed-helper check on an unlocked, disposable Mac. See LIVE_CHECK.md."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import plistlib
import pwd
import re
import select
import subprocess
import sys
import tempfile
import time


class Failure(Exception):
    pass


def require(ok, reason):
    if not ok:
        raise Failure(reason)


def gate(argv):
    require(len(argv) == 3 and argv[:2] == ["--live-calculator", "--helper-sha256"]
            and re.fullmatch("[a-f0-9]{64}", argv[2])
            and os.getenv("RT_DISPOSABLE_MAC") == "1", "explicit_opt_in_required")
    require(sys.platform == "darwin" and os.getuid() == os.geteuid() != 0
            and int(platform.mac_ver()[0].split(".")[0]) >= 13, "disposable_mac_required")
    return argv[2]


def silent(command, env):
    return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                          stderr=subprocess.DEVNULL, timeout=10, env=env).returncode


def verified_helper(app, expected, env):
    helper = app / "Contents/Helpers/realtime-desktop"
    require(helper.resolve(strict=True) == helper and helper.is_file()
            and os.access(helper, os.X_OK), "invalid_install")
    info = plistlib.loads((app / "Contents/Info.plist").read_bytes())
    require(info["CFBundleIdentifier"] == "com.cdreetz.RealtimeDesktop"
            and info["CFBundleExecutable"] == "RealtimeDesktop", "wrong_application")
    verify = ["/usr/bin/codesign", "--verify", "--strict"]
    require(silent([*verify, "--deep", app], env) == 0
            and silent([*verify, helper], env) == 0, "signature_failed")
    digest = hashlib.sha256()
    with helper.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    require(digest.hexdigest() == expected, "unexpected_helper")
    require(silent([helper, "--check-host"], env) == 0, "accessibility_unavailable")
    return helper


@contextmanager
def controller(helper, env, connect):
    with subprocess.Popen([helper, "--launcher", "--live"], env=env, cwd=env["TMPDIR"],
                          start_new_session=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL) as child:
        try:
            require(select.select([child.stdout], [], [], 8)[0], "startup_timeout")
            line = os.read(child.stdout.fileno(), 160)
            match = re.fullmatch(rb"http://127\.0\.0\.1:([1-9][0-9]{0,4})/#token=([A-Za-z0-9]{40})\n", line)
            require(match and int(match[1]) <= 65535 and child.poll() is None, "invalid_link")
            host = "127.0.0.1:" + match[1].decode()
            with connect("ws://" + host + "/ws", origin="http://" + host, proxy=None,
                         open_timeout=3, close_timeout=2, max_size=32768) as ws:
                ws.send(json.dumps(dict(type="auth", token=match[2].decode())))
                yield ws
        finally:
            child.stdin.close()
            try:
                code = child.wait(timeout=4)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
                raise Failure("helper_hung") from None
        require(code == 0, "helper_exit")


class Desktop:
    """Observe AppKit identity and WindowServer position independently of AX."""
    def __init__(self, env):
        # Lazy imports keep the guard tests usable on a Linux build host.
        from AppKit import NSApplicationActivateIgnoringOtherApps, NSScreen, NSWorkspace
        from Foundation import NSDate, NSRunLoop
        import Quartz

        self.env = env
        self.workspace = NSWorkspace.sharedWorkspace()
        self.activation_options = NSApplicationActivateIgnoringOtherApps
        self.quartz = Quartz
        self.tick = lambda: NSRunLoop.currentRunLoop().runUntilDate_(
            NSDate.dateWithTimeIntervalSinceNow_(0.02))
        self.original = self.workspace.frontmostApplication()
        self.owned = None
        self.window = None
        self.width = Quartz.CGDisplayBounds(Quartz.CGMainDisplayID()).size.width
        require(self.original and self.width >= 1024, "invalid_desktop")
        main = NSScreen.screens()[0]
        frame = main.visibleFrame()
        self.left = frame.origin.x
        self.right = self.left + frame.size.width
        self.top = main.frame().size.height - frame.origin.y - frame.size.height

    def calculators(self):
        return [app for app in self.workspace.runningApplications()
                if app.bundleIdentifier() == "com.apple.calculator"]

    def before_launch(self):
        # Also catch a starting, hidden or not yet registered Calculator.
        require(silent(["/usr/bin/pgrep", "-x", "Calculator"], self.env) == 1
                and not self.calculators(), "calculator_already_running")
        require(self.workspace.frontmostApplication() == self.original, "unexpected_focus")
        self.start = time.time()

    def wait(self, predicate, reason):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            self.tick()
            if predicate():
                return
        raise Failure(reason)

    def claim(self):
        self.wait(self.calculators, "calculator_missing")
        apps = self.calculators()
        require(len(apps) == 1, "ambiguous_calculator")
        app = apps[0]
        require(app.launchDate() and app.launchDate().timeIntervalSince1970() >= self.start
                and app.executableURL().path() ==
                "/System/Applications/Calculator.app/Contents/MacOS/Calculator",
                "calculator_identity")
        self.owned = app

    def verify(self):
        require(self.owned and not self.owned.isTerminated()
                and self.calculators() == [self.owned], "calculator_changed")
        require(self.workspace.frontmostApplication() in (self.original, self.owned),
                "unexpected_focus")

    def launch_observation(self):
        """Single read after failure. Never adopt, move or quit an unclaimed process."""
        self.tick()
        apps = self.calculators()
        if not apps:
            return "missing"
        if len(apps) != 1:
            return "ambiguous"
        app = apps[0]
        q = self.quartz
        flags = q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements
        rows = q.CGWindowListCopyWindowInfo(flags, 0)
        if rows is None:
            return "unknown"
        visible = any(w.get(q.kCGWindowLayer) == 0 and
                      w.get(q.kCGWindowOwnerPID) == app.processIdentifier() for w in rows)
        front = self.workspace.frontmostApplication() == app
        return ("visible" if visible else "not_visible") + ("_focused" if front else "_unfocused")

    def read_window(self, front):
        """Return the same Calculator window only when both sources agree on focus."""
        self.verify()
        q = self.quartz
        flags = q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements
        # WindowServer orders windows front to back. Filtering by Calculator
        # first would accept it behind another window during a focus change.
        windows = [w for w in q.CGWindowListCopyWindowInfo(flags, 0)
                   if w.get(q.kCGWindowLayer) == 0]
        matches = [w for w in windows if w.get(q.kCGWindowOwnerPID) == self.owned.processIdentifier()]
        require(len(matches) <= 1, "ambiguous_window")
        if not matches:
            return None
        number = matches[0][q.kCGWindowNumber]
        require(self.window is None or number == self.window, "window_replaced")
        if (self.workspace.frontmostApplication() != front
                or windows[0].get(q.kCGWindowOwnerPID) != front.processIdentifier()):
            return None
        return matches[0]

    def positioned(self, side):
        window = self.read_window(self.owned)
        if window is None:
            return False
        if self.window is None:
            self.window = window[self.quartz.kCGWindowNumber]
        # Calculator keeps its native width. The right edge should land
        # against the usable frame, including when the Dock is at the side.
        if side is None:
            return True
        bounds = window[self.quartz.kCGWindowBounds]
        x, width = bounds["X"], bounds["Width"]
        if side == "left":
            return abs(x - self.left) <= 3
        return (abs(x + width - self.right) <= 3
                and (side != "top_right" or abs(bounds["Y"] - self.top) <= 3))

    def restore(self):
        self.verify()
        require(not self.original.isTerminated(), "original_app_closed")
        if self.workspace.frontmostApplication() != self.original:
            require(self.positioned(None), "calculator_changed")
            self.original.activateWithOptions_(self.activation_options)
        self.wait(lambda: self.read_window(self.original) is not None,
                  "focus_restore_failed")

    def cleanup(self):
        # Never quit by name or PID. A failed identity check leaves the
        # unknown process alone for the disposable account operator.
        if self.owned is None or self.window is None:
            return
        self.restore()
        require(self.read_window(self.original) is not None, "calculator_changed")
        require(self.owned.terminate(), "quit_failed")
        self.wait(self.owned.isTerminated, "quit_timeout")
        require(self.workspace.frontmostApplication() == self.original, "focus_restore_failed")


def launch_failure(detail, desktop):
    # Classify known diagnostics without ever reporting host text verbatim.
    category = "unknown"
    prefixes = {
        "Calculator is visible but another app has focus": "focus_mismatch",
        "Calculator is visible. macOS didn’t report keyboard focus": "focus_unknown",
        "I couldn’t find a visible Calculator window on this Space": "no_window",
        "The original Calculator window is gone": "replaced",
        "Could not verify Calculator in front": "unverified",
        "Launch Services": "launch_services",
    }
    if isinstance(detail, str):
        category = next((code for prefix, code in prefixes.items() if detail.startswith(prefix)), category)
    try:
        observed = desktop.launch_observation()
    except Exception:
        observed = "unknown"
    return Failure(f"open_{category}_observed_{observed}")


def exercise(ws, desktop):
    ready = json.loads(ws.recv(timeout=3))
    require(ready["type"] == "ready" and ready["platform"] == "macos" and ready["live"] is True
            and all(ready[k] is False for k in ("remote", "agent", "tasks", "voice", "tts")),
            "unexpected_session")
    timings = {}
    used = set()

    def text(words, final):
        ws.send(json.dumps(dict(type="text", text=words, final=final)))

    for kind, words, side in [
        ("open_app", "Open Calculator", None),
        ("snap_window", "Move it to the top right.", "top_right"),
        ("focus_app", "Focus Calculator", None),
        ("snap_window", "Move Calculator left", "left"),
        ("snap_window", "Move Calculator right", "right"),
    ]:
        early = kind == "open_app"
        if early:
            desktop.before_launch()
        elif kind == "focus_app":
            desktop.restore()
        else:
            require(desktop.positioned(None), "lost_focus")
        expected = dict(kind=kind, app="calculator")
        if side:
            expected["layout"] = side
        started = time.monotonic()
        text(words, not early)
        if early:
            text(words + " and", False)
        running = None
        completed = False
        for _ in range(48):
            event = json.loads(ws.recv(timeout=5))
            if event["type"] == "action":
                require(event["action"] == expected and event["early"] is early
                        and not completed, "unexpected_action")
                if running is None:
                    require(event["status"] == "running" and event["id"] not in used, "bad_start")
                    running = event["id"]
                    used.add(running)
                    continue
                require(event["id"] == running, "unexpected_action_id")
                if early and event["status"] == "failed":
                    raise launch_failure(event.get("detail"), desktop)
                require(event["status"] == "done", "action_failed")
                if early:
                    require(event["detail"] == "Opened Calculator", "existing_calculator")
                    desktop.claim()
                elif kind == "focus_app":
                    require(event["detail"] == "Focused Calculator", "focus_not_via_ax")
                desktop.wait(lambda: desktop.positioned(side), "position_or_focus_failed")
                timings[side or kind] = round(1000 * (time.monotonic() - started), 1)
                completed = True
                if early:
                    # Prove the actual window was in front before the final.
                    text(words, True)
            elif event["type"] == "reply" and event["final"]:
                require(completed, "incomplete_turn")
                break
            else:
                require(event["type"] in ("state", "metric", "clear_audio", "transcript",
                                          "preview", "reply"), "unexpected_event")
        else:
            raise Failure("event_limit")
    return timings


def main(argv):
    try:
        expected = gate(argv)
        from websockets.sync.client import connect
        root = Path(pwd.getpwuid(os.getuid()).pw_dir) / "Applications/Realtime Desktop.app"
        with tempfile.TemporaryDirectory() as work:
            env = dict(HOME=work, TMPDIR=work, PATH="/usr/bin:/bin:/usr/sbin:/sbin")
            helper = verified_helper(root, expected, env)
            desktop = Desktop(env)
            try:
                with controller(helper, env, connect) as ws:
                    timings = exercise(ws, desktop)
            finally:
                desktop.cleanup()
        print(json.dumps({"status": "passed", "observed_ms": timings}))
        return 0
    except (Exception, KeyboardInterrupt) as error:
        # Do not print exception text, session URLs or desktop contents.
        reason = str(error) if isinstance(error, Failure) else "check_failed"
        print(json.dumps({"status": "failed", "reason": reason}))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
