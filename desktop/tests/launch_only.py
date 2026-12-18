"""Opt-in Mac helper check. Opens or focuses only the selected apps and leaves them open.

python3 tests/launch_only.py --allow-calculator --allow-chrome --helper /absolute/path/to/realtime-desktop

Select either app or both. The non-prompting helper preflight reports existing
Accessibility permission. Timings are helper dispatch-to-receipt milliseconds.
No provider by default. --prime-question runs a separate opt-in test, sending a
fixed arithmetic question per selected app to Prime Inference via RT_CHAT_API_KEY
and optional RT_PRIME_TEAM_ID. No mic, screenshots, window listing or files. The
numbered targets are deliberately unbound, so they cannot resolve even if a
regression skips the launch-only check. The test never moves or closes an app.
The separate --allow-window-check verifies two local visibility questions.
It records only membership of selected test apps and timings, never the list.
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
from time import monotonic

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
}

MODEL = "google/gemma-4-26b-a4b-it"


async def overlap(ui, apps, report):
    # The hosted question and the launch are in the same final transcript.
    # Require the actual native receipt, not a model's claim of success.
    await ui.expect("ready", platform="macos", live=True, limited=True, agent=True,
                    model=MODEL, remote=False, voice=False, tts=False)
    for app in apps:
        text, action, verified = LAUNCHES[app]
        report[app] = "unverified"
        start = monotonic()
        await ui.transcript(text.rstrip(".") + " and what is two plus two?", True)
        launch = await ui.expect("action", action=action, status="running", early=False)
        ident = remember(ui, launch)
        # This fails on an implementation that waits for activation first.
        model = await ui.expect("metric", label="Model start")
        times = {"model_start_ms": model["ms"]}
        report["overlap"][app] = times
        answered = activated = False
        while not (answered and activated):
            raw = await asyncio.wait_for(ui.ws.recv(), 28)
            event = json.loads(raw)
            kind = event["type"]
            if kind == "tasks":
                # The initial empty worker snapshot may arrive after the
                # first launch. Never accept a background job in this test.
                assert event["items"] == []
                continue
            if kind == "state":
                continue
            if kind == "metric":
                assert event["label"] != "Model start"
                continue
            elapsed = round(1000 * (monotonic() - start), 2)
            if kind == "reply":
                assert not answered and not event.get("interrupted")
                if event["text"].strip():
                    times.setdefault("first_text_ms", elapsed)
                if event["final"]:
                    assert re.search(r"\b(4|four)\b", event["text"], re.I)
                    times["answer_ms"] = elapsed
                    answered = True
            elif kind == "action":
                no_content(event)
                assert not activated and event["id"] == ident and event["action"] == action
                if event["status"] == "failed":
                    times["launch_failure_ms"] = elapsed
                assert event["status"] == "done" and event["detail"] in verified
                report[app] = verified[event["detail"]]
                report["ms"][app] = event["ms"]
                times["receipt_ms"] = elapsed
                activated = True
            else:
                raise AssertionError
        await ui.barrier()

BLOCKED = (
    ("Open a new Chrome window", dict(kind="chrome", mode="new_window")),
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


async def check_visibility(ui, apps, report):
    # This runs only with a fresh home, disabled planner, no voice provider
    # and an explicit local inventory opt-in. Never log the response.
    reports = report["visibility"] = []
    action = {"kind": "list_windows"}
    for text in ("Can you see my desktop?", "Hey, can you see my desktop, please?"):
        start = monotonic()
        await ui.transcript(text, True)
        event = await ui.expect("action", action=action, status="running", early=False)
        ident = remember(ui, event)
        result = await ui.expect("action", action=action, id=ident, early=False)
        row = {"question": text, "status": result["status"], "ms": result["ms"]}
        reports.append(row)
        assert result["status"] == "done"
        windows = result["windows"]
        assert all(set(w) == {"number", "owner", "focused"} for w in windows)
        names = {"calculator": "Calculator", "chrome": "Google Chrome"}
        row["listed"] = {key: any(w["owner"] == names[key] for w in windows) for key in apps}
        expected = " · ".join(f"{w['number']}. {w['owner']}" + (" (focused)" if w["focused"] else "")
                              for w in windows)
        assert expected and result["detail"] == expected
        first = await ui.expect("reply", final=False)
        assert expected in first["text"] and "screen contents" in first["text"]
        await ui.expect("reply", final=True, text=first["text"])
        row["answer_ms"] = round((monotonic() - start) * 1000, 2)
        await ui.barrier()
        assert any(row["listed"].values())


async def exercise(ui, apps, report, visibility=False):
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
        assert result["status"] == "done" and detail in verified
        await finish(ui, detail)
        report[app] = verified[detail]

    if visibility:
        await check_visibility(ui, apps, report)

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


async def check(helper, apps, report, prime_question, visibility=False):
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, TMPDIR=home, PATH="/usr/bin:/bin",
                   RT_STATE_DIR=str(Path(home) / "tasks"))
        report["accessibility"] = await accessibility(helper, env)
        if prime_question:
            report["overlap"] = {}
            env.update(RT_CHAT_BASE_URL="https://api.pinference.ai/api/v1", RT_CHAT_MODEL=MODEL,
                       RT_CHAT_API_KEY=os.environ["RT_CHAT_API_KEY"])
            if "RT_PRIME_TEAM_ID" in os.environ:
                env["RT_PRIME_TEAM_ID"] = os.environ["RT_PRIME_TEAM_ID"]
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
                if prime_question:
                    await overlap(ui, apps, report)
                else:
                    await exercise(ui, apps, report, visibility)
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
    parser.add_argument("--allow-window-check", action="store_true",
                        help="Check the local window list without printing it or using a planner.")
    parser.add_argument("--prime-question", action="store_true",
                        help="Also ask Prime Inference a billable arithmetic question per app.")
    parser.add_argument("--helper", type=Path, required=True)
    args = parser.parse_args()
    if args.prime_question and args.allow_window_check:
        parser.error("Run the window check separately, without a provider.")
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
        asyncio.run(asyncio.wait_for(check(args.helper.resolve(strict=True), apps, report,
                                           args.prime_question, args.allow_window_check),
                                     65 if args.prime_question else 30))
    except (Exception, KeyboardInterrupt) as exc:
        # No launcher URL, token, server error, host text or path in output.
        point = exc.__traceback__
        while point:
            if point.tb_frame.f_code.co_filename == __file__:
                report["failed_line"] = point.tb_lineno
            point = point.tb_next
        print(json.dumps(dict(report, passed=False)))
        return 1
    print(json.dumps(dict(report, passed=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
