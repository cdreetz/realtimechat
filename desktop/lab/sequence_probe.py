"""Prime diagnostic. Replay two generated commands with a fake display and mouse."""
import os
from pathlib import Path
import tempfile
import time
import wave

import numpy as np
from playwright.sync_api import expect, sync_playwright

from check import sample
from click_check import FIXTURE
from points_check import BASE, event


def command(text):
    pcm = sample(text)
    voiced = np.flatnonzero(np.abs(pcm) > 0.01)
    return pcm[voiced[0]:voiced[-1] + 1]


def probe(pw, first, second, gap, barge):
    model = os.environ.get("RT_BENCH_MODEL", "gpt-6-luna")
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    rate = 24000
    audio = np.concatenate([np.zeros(rate), first, np.zeros(gap * 24), second])
    print(f"Two commands · {model} · gap {gap} ms · interruptions {barge}", flush=True)
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "commands.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, rate, 0, "NONE", ""))
            track = np.concatenate([audio, np.zeros(rate * 30)])
            output.writeframes((np.clip(track, -1, 1) * 32767).astype("<i2").tobytes())
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + str(path)])
        page = browser.new_page(viewport={"width": 1230, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(FIXTURE.split("window.WebSocket =")[0] + "fixture.surface='monitor';")
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value=model)
        expect(page.locator("#models")).to_contain_text(model)
        page.locator("#endpoint").fill("350")
        page.locator("#barge").set_checked(barge)
        expect(page.locator("#sync")).to_have_text("Applied")
        page.locator("#share").click()
        page.locator("#allowClicks").check()
        expect(page.locator("#clickStatus")).to_contain_text("Clicks on")
        observed = []

        def receive(raw):
            msg = event(raw)
            kind = msg.get("type")
            if kind == "timing" and msg.get("event") in (
                    "endpoint", "tool_result", "interrupted", "done", "error"):
                print(msg["turn"], msg["event"], msg["ms"], msg.get("tool", ""), msg.get("status", ""))
                observed.append((msg["turn"], msg["event"]))
            elif kind == "transcript":
                print(msg["turn"], msg["text"][:150])
            elif kind == "error":
                observed.append((0, "error"))

        opened.value.on("framereceived", receive)
        page.locator("#mic").click()
        # Observe both commands even if early playback suppresses the second.
        start = time.monotonic()
        page.wait_for_timeout(int(len(audio) * 1000 / rate) + 1500)
        while time.monotonic() - start < len(audio) / rate + 10:
            if (2, "done") in observed or (0, "error") in observed:
                break
            if (1, "done") in observed and (2, "endpoint") not in observed:
                break
            page.wait_for_timeout(100)
        print("Simulated clicks", page.evaluate("syntheticDisplay.clicks"), flush=True)
        page.locator("#stop").click()
        browser.close()
        assert not any(status == "error" for _, status in observed)


if __name__ == "__main__":
    try:
        with sync_playwright() as playwright:
            first = command("Click the blue Save button once.")
            second = command("Now click the red Cancel button once.")
            for gap_ms, interruptions in [(600, True), (600, False), (1800, True)]:
                probe(playwright, first, second, gap_ms, interruptions)
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("sequence_probe.py")]
        print("Sequence probe failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
