"""Prime browser test. Generated voice, fake screen, stubbed Mac. No OS input."""
import os
from pathlib import Path
import tempfile
import wave

import numpy as np
from playwright.sync_api import expect, sync_playwright

from check import sample
from click_check import FIXTURE
from points_check import BASE, event


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    pcm = sample("Click the blue Save button on my screen once.")
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "speech.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", ""))
            data = np.concatenate([np.zeros(24000), pcm, np.zeros(24000 * 60)])
            audio.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + str(path)])
        page = browser.new_page(viewport={"width": 1230, "height": 900},
                                screen={"width": 1280, "height": 720}, color_scheme="dark")
        page.add_init_script(FIXTURE.split("window.WebSocket =")[0] + "fixture.surface='monitor';")
        failures, events = [], []

        def receive(raw):
            msg = event(raw)
            if msg.get("type") == "timing":
                events.append(msg)
                print(msg["turn"], msg["event"], msg["ms"], msg.get("tool", ""), msg.get("status", ""), flush=True)
            elif msg.get("type") == "error":
                failures.append("gateway")
            elif msg.get("type") == "transcript":
                print("Transcript", msg["text"][:120], flush=True)

        page.on("pageerror", lambda _: failures.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value="gpt-6.2-sol")
        expect(page.locator("#models")).to_contain_text("gpt-6.2-sol")
        page.locator("#share").click()
        page.locator("#allowClicks").check()
        expect(page.locator("#clickStatus")).to_contain_text("Clicks on")
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") in ("answer_done","error"),timeout=55000):
            page.locator("#mic").click()
        assert not failures, failures
        page.wait_for_selector("#timingLog .timing-row[data-event=done]")
        print("Summary",page.locator("#timingSummary").inner_text(), flush=True)
        if os.environ.get("RT_SCREENSHOT"):
            page.screenshot(path="/tmp/voice-harness.png")
        names = [e["event"] for e in events]
        assert all(e["source"] == "speech" for e in events)
        assert events[0]["sample_end"] > 0
        assert names[:5] == ["speech_end","endpoint","asr_commit","asr_final","submitted"]
        assert names.count("model_request") >= 3 and names.count("first_delta") >= 2
        for tool in ("view_window","click"):
            parts = [e for e in events if e.get("tool") == tool]
            assert [e["event"] for e in parts] == ["tool_ready","tool_dispatch","tool_result"]
            assert len({e["call_id"] for e in parts}) == 1
            assert parts[-1]["status"] == "ok"
        assert [e for e in events if e.get("input_posted")] == [parts[-1]]
        assert len(page.evaluate("syntheticDisplay.clicks")) == 1
        expect(page.locator("#timingSummary")).to_contain_text("Speech → click ack")
        expect(page.locator(".timing-row.tm-posted small")).to_contain_text("Mac round trip")
        expect(page.locator(".tm-longest")).to_have_count(1)
        expect(page.locator("#timingTotals")).to_contain_text("End detection")
        expect(page.locator("#timingTotals")).to_contain_text("Model")
        page.locator("#timingZoom").click()
        expect(page.locator("#chat")).to_be_hidden()
        expect(page.locator("#timingLog")).to_be_visible()
        page.locator("#timingZoom").click()
        expect(page.locator(".receipt[data-tool=click]")).to_contain_text("Mouse input posted")
        assert page.locator("#chat").bounding_box()["height"] > 175
        page.locator("#mic").click()
        page.locator("#question").fill("What is two plus two? Just the answer.")
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") in ("answer_done","error"),timeout=30000):
            page.locator("#send").click()
        assert not failures and len(page.evaluate("syntheticDisplay.clicks")) == 1
        expect(page.locator("#chat .assistant").last.locator(".no-tools")).to_have_text("Text only · No tool calls")
        assert any(e["source"] == "typed" and e["event"] == "submitted" and e["ms"] == 0 for e in events)
        page.locator("#timingTurn").select_option("1")
        expect(page.locator("#timingSummary")).to_contain_text("Speech → click ack")
        print("Speech, agent rounds, click, browser acknowledgement, text follow-up and turn history passed.")
        page.locator("#stop").click()
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("timing_check.py")]
        print("Timing check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
