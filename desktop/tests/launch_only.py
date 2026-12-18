"""Opt-in Mac helper check. Opens or focuses only the selected apps and leaves them open.

python3 tests/launch_only.py --allow-calculator --allow-chrome --helper /absolute/path/to/realtime-desktop

Use a test account and the signed app's helper for the optional new window
check. Add --allow-new-chrome-window alongside --allow-chrome to request one
fresh window after verified activation. It stays open. The test checks the
native creation receipt without reading tabs or page contents.

Select either app or both. The non-prompting helper preflight reports existing
Accessibility permission. Timings are helper dispatch-to-receipt milliseconds.
No provider, mic, screenshot, window listing, file request or approval. The
numbered targets are deliberately unbound, so they cannot resolve even if a
regression skips the launch-only check. The test never moves or closes an app.
"""
import argparse
import asyncio
import inspect
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import websockets

from desktop_awareness import Panel


LAUNCHES = {
    "calculator": ("Open Calculator.", dict(kind="open_app", app="calculator"), {
        "Opened Calculator": "opened",
        "Focused Calculator": "focused",
        "Calculator is already in front": "already_in_front",
    }),
    "chrome": ("Open Chrome.", dict(kind="chrome", mode="open"), {
        "Google Chrome is in front.": "in_front",
        "Google Chrome is already in front.": "already_in_front",
    }),
    "new_chrome_window": ("Open a new Google Chrome window.", dict(kind="chrome", mode="new_window"), {
        "Opened a new Google Chrome window.": "opened",
    }),
}

BLOCKED = (
    ("Focus window one", dict(kind="focus_window", target="window 1")),
    ("Move window two left", dict(kind="place_window", target="window 2", layout="left")),
    ("Inspect window one", dict(kind="inspect_window", target="window 1")),
    ("Click control 1", dict(kind="press_control", number=1)),
    ("Press the seven button in Calculator.", dict(kind="activate_control", app="calculator")),
    ("Type in Notes: local fixture", dict(kind="type_text", app="notes", text="local fixture")),
)


def no_content(action):
    assert not {"windows", "owner", "controls", "image", "frame", "path", "file"}.intersection(action)


def remember(ui, action):
    ident = action["id"]
    assert type(ident) is int and ident > 0 and ident not in ui.ids
    no_content(action)
    ui.ids.add(ident)
    return ident


async def finish(ui, detail):
    await ui.expect("reply", final=False, text=detail)
    final = await ui.expect("reply", final=True, text=detail)
    assert not final.get("interrupted")
    await ui.barrier()


async def exercise(ui, apps, report):
    await ui.expect("ready", platform="macos", live=True, limited=True,
                    agent=False, tasks=False, remote=False, voice=False, tts=False)
    for app in apps:
        report[app] = "unverified"
        text, action, verified = LAUNCHES[app]
        await ui.transcript(text, True)
        start = await ui.expect("action", action=action, status="running", early=False)
        ident = remember(ui, start)
        result = await ui.expect("action", action=action, id=ident, early=False)
        no_content(result)
        assert type(result["ms"]) is int and result["ms"] >= 0
        report["ms"][app] = result["ms"]
        # Activation and explicit creation have separate native receipts.
        # Neither can satisfy the other, and neither accepts a tiled pair.
        detail = result["detail"]
        if app == "new_chrome_window" and result["status"] == "failed":
            for known in ("Only existing Chrome windows", "A new Chrome window appeared behind",
                          "No visible Chrome window", "Chrome did not take focus",
                          "The new Chrome window did not remain visible", "More than one new Chrome window"):
                if detail.startswith(known):
                    report["verification"] = known
        assert result["status"] == "done" and detail in verified
        await finish(ui, detail)
        report[app] = verified[detail]

    for text, action in BLOCKED:
        kind = action["kind"]
        report["restrictions"][kind] = "unverified"
        await ui.transcript(text, True)
        # A normal host failure, running or approval event is a failure.
        # Require denial before host dispatch or collecting control labels.
        refused = await ui.expect("action", action=action, status="failed", early=False)
        remember(ui, refused)
        detail = refused["detail"]
        assert detail.startswith("Launch only.")
        await finish(ui, detail)
        report["restrictions"][kind] = "blocked"


async def accessibility(helper, env):
    # This is the same non-prompting check as the installed launcher.
    # Permission denied is expected on a launch-only installation.
    proc = await asyncio.create_subprocess_exec(
        helper, "--check-host", env=env, cwd=env["HOME"], stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT)
    try:
        output, _ = await asyncio.wait_for(proc.communicate(), 5)
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    if proc.returncode == 1 and b"Accessibility denied." in output:
        return "denied"
    assert proc.returncode == 0 and b"Desktop session and accessibility preflight passed." in output
    return "granted"


async def check(helper, apps, report):
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, TMPDIR=home, PATH="/usr/bin:/bin",
                   RT_STATE_DIR=str(Path(home) / "tasks"))
        report["accessibility"] = await accessibility(helper, env)
        proc = await asyncio.create_subprocess_exec(
            helper, "--launcher", "--launch-only", env=env, cwd=home,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL)
        try:
            line = await asyncio.wait_for(proc.stdout.readline(), 8)
            match = re.fullmatch(rb"http://127\.0\.0\.1:([1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})\n", line)
            assert match and int(match[1]) <= 65535
            host = "127.0.0.1:" + match[1].decode("ascii")
            options = {"proxy": None} if "proxy" in inspect.signature(websockets.connect).parameters else {}
            async with websockets.connect("ws://" + host + "/ws", origin="http://" + host,
                                          open_timeout=3, close_timeout=1, max_size=32768,
                                          **options) as socket:
                ui = Panel(socket)
                await ui.send(type="auth", token=match[2].decode("ascii"))
                await exercise(ui, apps, report)
        finally:
            proc.stdin.close()
            try:
                await asyncio.wait_for(proc.wait(), 4)
            finally:
                if proc.returncode is None:
                    proc.kill()
                    await proc.wait()
        assert proc.returncode == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-calculator", action="store_true")
    parser.add_argument("--allow-chrome", action="store_true")
    parser.add_argument("--allow-new-chrome-window", action="store_true",
                        help="Request one blank window after --allow-chrome and leave it open.")
    parser.add_argument("--helper", type=Path, required=True)
    args = parser.parse_args()
    if args.allow_new_chrome_window and not args.allow_chrome:
        parser.error("--allow-new-chrome-window requires --allow-chrome.")
    # Declaration order gates creation on a successful Chrome activation.
    # Repeated flags still request a single window, with no automatic retry.
    apps = [app for app in LAUNCHES if getattr(args, "allow_" + app)]
    if not apps:
        parser.error("Select --allow-calculator, --allow-chrome or both.")
    if not __debug__ or sys.platform != "darwin" or os.getuid() == 0:
        parser.error("Use a signed-in Mac account with Python assertions enabled.")
    if not args.helper.is_absolute() or not args.helper.is_file() or not os.access(args.helper, os.X_OK):
        parser.error("--helper must be an absolute path to the executable.")
    report = {app: "not_started" for app in apps}
    report.update(accessibility="unknown", ms={}, restrictions={})
    try:
        asyncio.run(asyncio.wait_for(check(args.helper.resolve(strict=True), apps, report), 30))
    except (Exception, KeyboardInterrupt):
        # No launcher URL, token, server error, host text or path in output.
        print(json.dumps(dict(report, passed=False)))
        return 1
    print(json.dumps(dict(report, passed=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
