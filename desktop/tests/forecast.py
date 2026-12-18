"""Opt-in macOS helper check using public National Weather Service forecasts.

python3 tests/forecast.py --helper /absolute/path/to/realtime-desktop --live-weather

One credential-free launch-only session. The only mail decisions are declines
and Stop. No inbox, model, display capture or microphone is requested.
The same weekend forecast is repeated directly to exercise the helper cache.
Missing cities may be fetched again. A complete weather outage fails the test.
Optional --allow-calculator and --allow-chrome each open or focus the named
app during a further forecast request and leave it open. Neither is enabled
by default. --allow-chrome also asks explicitly for Chrome in the initial
sender search. --question-first reverses the later request using an explicit "also".
Timings measure UI messages, not audio playback.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from desktop_awareness import Panel
from launch_only import LAUNCHES, no_content, remember


REQUEST = ("find the last email from jeff so i can write a response.. "
           "also can you check on the weather in Texas this weekend")
WITH_CHROME = "hey can you open chrome and go to my email and " + REQUEST
DIRECT = "What's the weather in Texas this weekend?"
MAIL = {"kind": "gmail_search"}
FORECAST = {"kind": "forecast"}
HEADER = "Forecasts for three Texas cities this weekend, in Fahrenheit."
SKY = (r"(?:(?:storms possible|wintry weather possible|rain possible|fog possible|"
       r"mostly sunny|sunny|mostly clear|partly cloudy|cloudy), )?")
VALUE = SKY + r"(?:high|tonight's low) of -?[0-9]{1,3}"
DAY = rf"(?:unavailable|{VALUE})"
WEEKEND = rf"(?:forecast unavailable|(?:Saturday, {DAY}\. )?Sunday, {DAY})"
ANSWER = re.compile(re.escape(HEADER) + "".join(
    rf" {name}, ({WEEKEND})\." for name in ("Dallas", "Austin", "Houston")))


def check_weather(text):
    match = ANSWER.fullmatch(text)
    assert match
    periods = cities = 0
    for part in match.groups():
        if part == "forecast unavailable":
            continue
        readings = re.findall(r" of (-?[0-9]+)", part)
        assert readings and all(-120 <= int(temp) <= 140 for temp in readings)
        periods += len(readings)
        cities += 1
    assert cities > 0
    return {"cities": cities, "periods": periods}


class ForecastPanel(Panel):
    def __init__(self, ws):
        super().__init__(ws)
        self.pulses = set()

    async def send(self, **message):
        # Enforce deny-only at the outbound boundary, even for stale IDs.
        if message["type"] == "approve":
            assert message["allow"] is False and message["id"] in self.ids
        else:
            assert message["type"] in {"auth", "heartbeat", "text", "stop"}
        await super().send(**message)

    async def event(self):
        # NWS can take longer than the regular four-second test timeout.
        # Renew this controller while waiting without relaxing event order.
        deadline = monotonic() + 10
        while monotonic() < deadline:
            try:
                raw = await asyncio.wait_for(self.ws.recv(), 1)
            except asyncio.TimeoutError:
                self.serial += 1
                self.pulses.add(self.serial)
                await self.send(type="heartbeat", id=self.serial)
                continue
            assert isinstance(raw, str)
            event = json.loads(raw)
            actual = event["type"]
            if actual == "heartbeat" and event["id"] in self.pulses:
                self.pulses.remove(event["id"])
                continue
            if actual in ("clear_audio", "state"):
                continue
            if actual == "metric":
                assert event["label"] != "Model start"
                continue
            if actual == "preview":
                assert event["actions"] == []
                continue
            if actual == "action":
                no_content(event)
            return event
        raise TimeoutError

    async def expect(self, kind, **fields):
        event = await self.event()
        assert event["type"] == kind and fields.items() <= event.items()
        return event


async def review(ui):
    event = await ui.expect("action", action=dict(MAIL, text="From: Jeff"),
                            status="approval", early=False)
    detail = event["detail"]
    assert all(word in detail for word in ("mail.google.com", "Chrome", "history", "No message"))
    return remember(ui, event)


async def reply(ui):
    first = await ui.expect("reply", final=False)
    assert first["text"] and not first.get("interrupted")
    final = await ui.expect("reply", final=True, text=first["text"])
    assert not final.get("interrupted")
    return final["text"]


async def forecast(ui, report, *, mixed, chrome=False):
    assert not chrome or mixed
    request = WITH_CHROME if chrome else REQUEST
    if mixed:
        # A whole mail request can arrive provisionally before the second
        # clause. Neither a launch nor a review may escape on this partial.
        await ui.transcript(request.split("..", 1)[0], False)
        await ui.barrier()
    start = monotonic()

    def elapsed():
        return round(1000 * (monotonic() - start), 2)

    await ui.transcript(request if mixed else DIRECT, True)
    if chrome:
        _, action, verified = LAUNCHES["chrome"]
        launch = await ui.expect("action", action=action, status="running", early=False)
        chrome_id = remember(ui, launch)
        report["chrome_start_ms"] = elapsed()
    if mixed:
        mail = await review(ui)
        report["review_ms"] = elapsed()
    running = await ui.expect("action", action=FORECAST, status="running", early=False)
    lookup = remember(ui, running)
    assert "National Weather Service" in running["detail"]
    report["running_ms"] = elapsed()
    def receipt(event):
        assert chrome and "chrome_ms" not in report
        assert event["type"] == "action" and event["action"] == action and event["id"] == chrome_id
        assert event["early"] is False and event["status"] == "done" and event["detail"] in verified
        report.update(chrome_ms=elapsed(), chrome=verified[event["detail"]])

    result = await ui.event()
    if chrome and result.get("id") == chrome_id:
        receipt(result)
        result = await ui.event()
    assert result["type"] == "action" and result["action"] == FORECAST and result["id"] == lookup
    assert result["early"] is False
    assert type(result["ms"]) is int and result["ms"] >= 0
    report["lookup_ms"] = result["ms"]
    report["available"] = result["status"] == "done"
    assert report["available"] and "National Weather Service" in result["detail"]
    text = await reply(ui)
    report["answer_ms"] = elapsed()
    report.update(check_weather(text))
    if chrome and "chrome_ms" not in report:
        receipt(await ui.event())
    await ui.barrier()
    if mixed:
        # The answer completed independently. Its final reply must leave the
        # mail decision live until this explicit Decline is acknowledged.
        await ui.send(type="approve", id=mail, allow=False)
        await ui.expect("action", action=MAIL, id=mail, status="cancelled", early=False)
        await ui.barrier()
        report["declined"] = True
    return text


async def launch_forecast(ui, app, reference, report, *, question_first=False):
    text, action, verified = LAUNCHES[app]
    start = monotonic()

    def elapsed():
        return round(1000 * (monotonic() - start), 2)

    request = ("Check the weather in Texas this weekend and also " + text
               if question_first else text.rstrip(".") + " and check the weather in Texas this weekend.")
    if question_first:
        await ui.transcript(request, False)
        await ui.barrier()
    await ui.transcript(request, True)
    report["transcript_ms"] = elapsed()
    # Both starts must precede either receipt. A serialized launch followed
    # by a forecast would otherwise pass when the lookup hits the cache.
    launch = await ui.expect("action", action=action, status="running", early=False)
    ident = remember(ui, launch)
    report["launch_start_ms"] = elapsed()
    lookup = await ui.expect("action", action=FORECAST, status="running", early=False)
    forecast_id = remember(ui, lookup)
    assert "National Weather Service" in lookup["detail"]
    report["running_ms"] = elapsed()

    first = None
    order = report["order"] = []
    while "launch" not in order or "answer" not in order:
        event = await ui.event()
        at = elapsed()
        if event["type"] == "action":
            assert event["early"] is False
            assert type(event["ms"]) is int and event["ms"] >= 0
            if event["id"] == ident:
                assert "launch" not in order and event["action"] == action
                report.update(receipt_ms=at, launch_ms=event["ms"])
                assert event["status"] == "done" and event["detail"] in verified
                report["launch"] = verified[event["detail"]]
                order.append("launch")
            else:
                assert event["id"] == forecast_id and event["action"] == FORECAST
                assert "forecast" not in order
                report.update(forecast_receipt_ms=at, lookup_ms=event["ms"])
                assert event["status"] == "done" and "National Weather Service" in event["detail"]
                order.append("forecast")
        else:
            assert event["type"] == "reply" and not event.get("interrupted")
            assert "forecast" in order and "answer" not in order
            if first is None:
                assert event["final"] is False and event["text"]
                first = event["text"]
                report["first_text_ms"] = at
            else:
                assert event["final"] is True and event["text"] == first
                report.update(check_weather(first))
                report.update(answer_ms=at, same_forecast=first == reference)
                order.append("answer")
    await ui.barrier()


async def exercise(ui, report, apps=()):
    await ui.expect("ready", platform="macos", live=True, limited=True, agent=False,
                    tasks=False, remote=False, voice=False, tts=False)
    first = await forecast(ui, report["mixed_cold"], mixed=True, chrome="chrome" in apps)
    await ui.transcript("Find the last email from Jeff.", True)
    pending = await review(ui)
    guidance = await reply(ui)
    assert "Review the Gmail search" in guidance
    await ui.barrier()
    await ui.send(type="stop")
    await ui.expect("mic", enabled=False)
    await ui.expect("action", action=MAIL, id=pending, status="cancelled", early=False)
    await ui.barrier()
    # Only a stale decline is safe to replay in an actual Mac session.
    await ui.send(type="approve", id=pending, allow=False)
    await ui.barrier()
    report["stopped"] = True
    repeated = await forecast(ui, report["direct_repeat"], mixed=False)
    report["same_forecast"] = first == repeated
    for app in apps:
        report[app] = {}
        await launch_forecast(ui, app, repeated, report[app],
                              question_first=report.get("question_first", False))


async def check(helper, report, apps=()):
    with tempfile.TemporaryDirectory() as home:
        env = dict(HOME=home, TMPDIR=home, PATH="/usr/bin:/bin", RT_STATE_DIR=str(Path(home) / "tasks"),
                   RT_FORECASTS="1")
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
                ui = ForecastPanel(socket)
                await ui.send(type="auth", token=match[2].decode("ascii"))
                await exercise(ui, report, apps)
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
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--helper", type=Path, required=True)
    parser.add_argument("--live-weather", action="store_true", required=True,
                        help="Allow the helper to request public NWS forecasts for three Texas cities.")
    parser.add_argument("--allow-calculator", action="store_true",
                        help="Open or focus Calculator during a forecast and leave it open.")
    parser.add_argument("--allow-chrome", action="store_true",
                        help="Open or focus Chrome with the mail review and a later forecast. Leave Chrome open.")
    parser.add_argument("--question-first", action="store_true",
                        help="Put the forecast before each selected app launch.")
    args = parser.parse_args()
    apps = [app for app in ("calculator", "chrome") if getattr(args, "allow_" + app)]
    if args.question_first and not apps:
        parser.error("--question-first requires a selected app")
    if not __debug__ or sys.platform != "darwin" or os.getuid() == 0:
        parser.error("Use a signed-in Mac account with Python assertions enabled.")
    if not args.helper.is_absolute() or not args.helper.is_file() or not os.access(args.helper, os.X_OK):
        parser.error("--helper must be an absolute path to the executable.")
    report = {"mixed_cold": {}, "direct_repeat": {}, "stopped": False}
    if args.question_first:
        report["question_first"] = True
    try:
        asyncio.run(asyncio.wait_for(check(args.helper.resolve(strict=True), report, apps),
                                     38 + 10 * len(apps)))
    except (Exception, KeyboardInterrupt) as exc:
        # No raw content, launcher URLs, paths or provider errors in the log.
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
