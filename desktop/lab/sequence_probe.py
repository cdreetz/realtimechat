"""Prime browser regression. Two generated commands, fake display and mouse only."""
import os
from pathlib import Path
import tempfile
import wave

import numpy as np
from playwright.sync_api import expect, sync_playwright

from check import sample
from click_check import FIXTURE
from points_check import BASE, event, select_model


MODEL = os.environ.get("RT_BENCH_MODEL", "gpt-6.2-sol")
DISPLAY = FIXTURE.split("window.WebSocket =")[0] + "fixture.surface='monitor';"
# Keep the first task open until Stop to force the queue path independently
# of model speed. The fake mouse does not post the event before cancellation.
HOLD_CLICK = """
fixture.attempts = 0;
fixture.aborted = 0;
window.voiceLabClick = async (x, y, signal) => {
  fixture.attempts++;
  return new Promise(resolve => {
    const cancel = () => { fixture.aborted++; resolve('click_cancelled'); };
    if (signal.aborted) cancel();
    else signal.addEventListener('abort', cancel, {once:true});
  });
};
"""
# Delay only the first simulated mouse receipt until the second transcript
# is ready. This exercises queue drain even when the provider is very fast.
RELEASE_ON_QUEUE = """
const posted = window.voiceLabClick;
let release;
const queued = new Promise(resolve => release = resolve);
window.voiceLabClick = async (x, y, signal) => {
  await queued;
  return signal.aborted ? 'click_cancelled' : posted(x, y, signal);
};
window.WebSocket = class extends WebSocket {
  constructor(...args) {
    super(...args);
    this.addEventListener("message", e => {
      if (typeof e.data === 'string' && JSON.parse(e.data).type === 'queued') release();
    });
  }
};
"""


def command(text):
    pcm = sample(text)
    voiced = np.flatnonzero(np.abs(pcm) > 0.01)
    return pcm[voiced[0]:voiced[-1] + 1]


def probe(pw, first, second, barge, stop_queued=False, force_queue=False):
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    rate = 24000
    audio = np.concatenate([np.zeros(rate), first, np.zeros(600 * 24), second])
    print(f"Two commands · {MODEL} · gap 600 ms · interruptions {barge} · stop queued {stop_queued} · delay click {force_queue}", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "commands.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", ""))
            track = np.concatenate([audio, np.zeros(rate * 90)])
            output.writeframes((np.clip(track, -1, 1) * 32767).astype("<i2").tobytes())
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + str(path)])
        page = browser.new_page(viewport={"width": 1230, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(DISPLAY + (HOLD_CLICK if stop_queued else RELEASE_ON_QUEUE if force_queue else ""))
        failures, observed, receipts, words, mic = [], [], [], [], []
        page.on("pageerror", lambda _: failures.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page, MODEL)
        page.locator("#endpoint").fill("350")
        page.locator("#barge").set_checked(barge)
        # This is the FIFO-mode test. The default interruptible policy has
        # its own speech and action regression in interrupt_actions_check.py.
        page.locator("#setting-interrupt_actions").evaluate("el => { if (el.checked) el.click() }")
        expect(page.locator("#sync")).to_have_text("Applied")
        page.locator("#share").click()
        page.locator("#allowClicks").check()
        expect(page.locator("#clickStatus")).to_contain_text("Clicks on")

        def receive(raw):
            msg = event(raw)
            kind = msg.get("type")
            if kind == "timing" and msg.get("event") in (
                    "endpoint", "queued", "submitted", "screen_request", "screen_attached",
                    "model_request", "tool_dispatch", "tool_result",
                    "voice_interrupted", "interrupted", "done", "error"):
                print(msg["turn"], msg["event"], msg["ms"], msg.get("tool", ""), msg.get("status", ""))
                observed.append((msg["turn"], msg["event"]))
                if msg["event"] == "tool_result" and msg.get("input_posted"):
                    steps = [s["op"] for s in msg.get("steps", []) if s["status"] == "posted"]
                    if msg.get("tool") == "click" or (msg.get("tool") == "action" and steps == ["click"]):
                        receipts.append((msg["turn"], msg.get("status"), True))
                    else:
                        failures.append("unexpected input")
            elif kind == "transcript":
                print(msg["turn"], msg["text"][:150])
                words.append((msg["turn"], msg["text"].lower()))
            elif kind == "error":
                failures.append("gateway")

        def sent(raw):
            msg = event(raw)
            if msg.get("type") == "mic":
                mic.append(msg["active"])

        def terminal(raw):
            msg = event(raw)
            return msg.get("type") == "error" or (
                msg.get("type") == "timing" and msg.get("turn") == 2 and
                msg.get("event") in ("queued" if stop_queued else "done", "error"))

        ws = opened.value
        ws.on("framereceived", receive)
        ws.on("framesent", sent)
        with ws.expect_event("framereceived", predicate=terminal, timeout=18000 if stop_queued else 55000):
            page.locator("#mic").click()
        assert not failures and mic == [True]
        expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
        if stop_queued:
            assert (2, "queued") in observed and (1, "model_request") in observed
            with ws.expect_event("framereceived", predicate=lambda raw:
                                 event(raw).get("type") == "state" and event(raw).get("state") == "Ready",
                                 timeout=6000):
                page.locator("#stop").click()
            expect(page.locator("#mic")).to_have_attribute("aria-pressed", "false")
            expect(page.locator("#allowClicks")).not_to_be_checked()
            expect(page.locator("#voiceInbox > div")).to_have_count(0)
            assert page.evaluate("syntheticDisplay.track.readyState") == "ended"
            # A clean sample must be able to finish without reviving old work.
            with ws.expect_event("framereceived", predicate=lambda raw:
                                 event(raw).get("type") in ("answer_done", "error"), timeout=15000):
                page.locator("#sample").click()
            assert all((2, name) not in observed for name in ("submitted", "model_request", "tool_dispatch"))
            assert page.evaluate("syntheticDisplay.attempts === syntheticDisplay.aborted")
            assert not page.evaluate("syntheticDisplay.clicks") and not failures
            print("Stop cleared the queue and disarmed clicks. New voice sample completed.")
        else:
            clicks = page.evaluate("syntheticDisplay.clicks")
            print("Simulated clicks", clicks, "receipts", receipts, flush=True)
            assert [turn for turn, name in observed if name == "done"] == [1, 2]
            if force_queue:
                assert (2, "queued") in observed
            if (2, "queued") in observed:
                steps = [(2, "queued"), (1, "done"), (2, "submitted"), (2, "screen_request"),
                         (2, "screen_attached"), (2, "model_request")]
                positions = [observed.index(step) for step in steps]
                assert positions == sorted(positions), observed
                print("Queued speech got a fresh screenshot after the first action finished.")
            assert not any(name in ("interrupted", "error") for _, name in observed)
            assert [turn for turn, _ in words] == [1, 2]
            assert "save" in words[0][1] and "cancel" in words[1][1]
            expect(page.locator("#voiceInbox > div")).to_have_count(0)
            rows = page.locator("#chat .entry.user > span")
            expect(rows).to_have_count(2)
            assert [text.lower() for text in rows.all_text_contents()] == [text for _, text in words]
            assert receipts == [(1, "ok", True), (2, "ok", True)]
            assert len(clicks) == 2
            for (x, y), (cx, cy) in zip(clicks, [(800, 750), (200, 250)]):
                assert abs(x - cx) < 125 and abs(y - cy) < 90
            page.locator("#stop").click()
            print("Save and Cancel posted exactly once in order with the mic continuously on.")
        browser.close()


if __name__ == "__main__":
    try:
        with sync_playwright() as playwright:
            first = command("Click the blue Save button once.")
            second = command("Now click the red Cancel button once.")
            for interruptions in (True, False):
                probe(playwright, first, second, interruptions)
            probe(playwright, first, second, True, force_queue=True)
            probe(playwright, first, second, True, stop_queued=True)
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("sequence_probe.py")]
        print("Sequence probe failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
