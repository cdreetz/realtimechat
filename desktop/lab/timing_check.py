"""Prime browser test. Generated voice, fake screen, stubbed Mac. RT_ON_DEMAND=1 for the baseline."""
import math
import os
from pathlib import Path
import tempfile
import wave

import numpy as np
from playwright.sync_api import expect, sync_playwright

from check import sample
from click_check import FIXTURE
from points_check import BASE, event, select_model
from qwen_contract import PICKER, V3, wire_effort, wire_model

MODEL = os.environ.get("RT_BENCH_MODEL", "gpt-6.2-sol")
QWEN = MODEL == PICKER
EFFORT = os.environ.get("RT_QWEN_EFFORT", "off" if V3 else "low")


def check_first_request(turn, text, request, events, automatic):
    """Check the actual first model payload, not a later tool result or retained image."""
    assert request["model"] == wire_model(MODEL)
    if QWEN:
        assert request["reasoning_effort"] == wire_effort(EFFORT)
        if V3:
            assert request["temperature"] == 0 and request["repetition_penalty"] == 1
            assert request["top_p"] == 1 and request["top_k"] == 0
    user = request["messages" if QWEN else "input"][-1]
    assert user["role"] == "user"
    names = [e["event"] for e in events]
    if not automatic:
        assert user["content"] == text
        assert "screen_request" not in names and "screen_attached" not in names
        return
    expected = [
        {"type": "text", "text": text},
        {"type": "image_url", "image_url": {"url": f"[image:{turn}]"}},
    ] if QWEN else [
        {"type": "input_text", "text": text},
        {"type": "input_image", "image_url": f"[image:{turn}]"},
    ]
    assert user["content"] == expected
    assert names.count("screen_attached") == 1
    assert names.index("submitted") < names.index("screen_attached") < names.index("model_request")
    attach = events[names.index("screen_attached")]
    assert attach["status"] == "ok" and attach["capture_ms"] >= 0 and attach["wait_ms"] >= 0
    print(f"Turn {turn} attached frame {turn}, capture {attach['capture_ms']} ms, "
          f"wait {attach['wait_ms']} ms", flush=True)


def run():
    automatic = os.environ.get("RT_ON_DEMAND") != "1"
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
        failures, events, requests, transcripts = [], [], [], []

        def receive(raw):
            msg = event(raw)
            if msg.get("type") == "timing":
                events.append(msg)
                print(msg["turn"], msg["event"], msg["ms"], msg.get("tool", ""), msg.get("status", ""), flush=True)
            elif msg.get("type") == "error":
                failures.append("gateway")
            elif msg.get("type") == "transcript":
                transcripts.append(msg)
                print("Transcript", msg["text"][:120], flush=True)
            elif msg.get("type") == "trace" and msg.get("kind") == "request" and msg.get("stage") == "chat":
                requests.append(msg["data"])

        page.on("pageerror", lambda _: failures.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page, MODEL)
        if QWEN:
            assert EFFORT in (("none", "off", "low") if V3 else ("none", "low"))
            effort = page.locator("#setting-qwen_low_reasoning")
            if effort.is_checked() != (EFFORT == "low"):
                effort.evaluate("el => el.click()")
                expect(page.locator("#sync")).to_have_text("Applied")
        if "RT_ENDPOINT_MS" in os.environ:
            endpoint = os.environ["RT_ENDPOINT_MS"]
            page.locator("#endpoint").fill(endpoint)
            expect(page.locator("#sync")).to_have_text("Applied")
            expect(page.locator("#endpoint")).to_have_value(endpoint)
        expect(page.locator("#eachTurn")).to_be_checked()
        if not automatic:
            page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        page.locator("#allowClicks").check()
        expect(page.locator("#clickStatus")).to_contain_text("Clicks on")
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") in ("answer_done","error"),timeout=55000):
            page.locator("#mic").click()
        assert not failures, failures
        page.wait_for_selector("#timingLog .timing-row[data-event=done]")
        expect(page.locator("#timingSummary")).to_contain_text("Speech → click ack")
        if os.environ.get("RT_SCREENSHOT"):
            page.screenshot(path="/tmp/voice-harness.png")
        names = [e["event"] for e in events]
        assert all(e["source"] == "speech" for e in events)
        assert events[0]["sample_end"] > 0
        clicks = page.evaluate("syntheticDisplay.clicks")
        print("Predicted coordinates", clicks, flush=True)
        prefix = ["speech_end", "endpoint", "asr_commit"]
        if automatic:
            prefix.append("screen_request")
        prefix.extend(["asr_final", "submitted"])
        assert names[:len(prefix)] == prefix
        assert len(transcripts) == 1 and transcripts[0]["turn"] == 1
        assert len(requests) == names.count("model_request") >= (2 if automatic else 3)
        if QWEN and V3:
            completed = [e for e in events if e["event"] == "model_complete"]
            assert [e["round"] for e in completed] == list(range(1, len(requests)+1))
            details = page.locator(".timing-row[data-event=model_complete] small")
            expect(details).to_have_count(len(completed))
            for label in ("Engine first token", "tok/s", "input tokens cached"):
                expect(details.first).to_contain_text(label)
            for event_data in completed:
                engine = event_data["engine"]
                for key in ("ttft_ms", "decode_tps"):
                    assert math.isfinite(engine[key]) and engine[key] >= 0
                print("Native Qwen", event_data["round"], "TTFT ms", engine["ttft_ms"],
                      "decode tok/s", engine["decode_tps"], "prep ms", engine.get("prep_ms"),
                      "engine total ms", engine.get("e2e_ms"), "cached", engine.get("cached_tokens"),
                      "of", engine.get("prompt_tokens"), flush=True)
        assert names.count("first_delta") >= 2
        check_first_request(1, transcripts[0]["text"], requests[0], events, automatic)
        posted, = [e for e in events if e.get("input_posted")]
        if posted["tool"] == "action":
            assert sum(s["op"] == "click" and s["status"] == "posted" for s in posted["steps"]) == 1
        else:
            assert posted["tool"] == "click"
        for tool in ("view_window", posted["tool"]):
            parts = [e for e in events if e.get("tool") == tool]
            if automatic and tool == "view_window" and not parts:
                continue
            assert [e["event"] for e in parts] == ["tool_ready","tool_dispatch","tool_result"]
            assert len({e["call_id"] for e in parts}) == 1
            assert parts[-1]["status"] == "ok"
        assert [e for e in events if e.get("input_posted")] == [parts[-1]]
        assert len(clicks) == 1 and abs(clicks[0][0]-800) < 125 and abs(clicks[0][1]-750) < 90
        rounds = names[:events.index(parts[-1])].count("model_request")
        assert rounds == parts[-1]["round"]
        print("Every turn" if automatic else "On demand", "model rounds through click", rounds,
              "server ack", parts[-1]["ms"], "ms", page.locator("#timingSummary").inner_text(), flush=True)
        expect(page.locator(".timing-row.tm-posted small")).to_contain_text(
            "Local sequence" if posted["tool"] == "action" else "Mac round trip")
        expect(page.locator(".tm-longest")).to_have_count(1)
        expect(page.locator("#timingTotals")).to_contain_text("End detection")
        expect(page.locator("#timingTotals")).to_contain_text("Model")
        page.locator("#timingZoom").click()
        expect(page.locator("#chat")).to_be_hidden()
        expect(page.locator("#timingLog")).to_be_visible()
        page.locator("#timingZoom").click()
        if posted["tool"] == "click":
            expect(page.locator(".receipt[data-tool=click]")).to_contain_text("Mouse input posted")
        else:
            expect(page.locator(".receipt[data-tool=action]")).to_contain_text("Steps sent")
        if automatic:
            assert names.index("action_screen") > names.index("tool_result")
            after = events[names.index("action_screen")]
            assert after["settle_reason"] in ("budget", "immediate", "stable_change"), after
            assert after["settle_ms"] >= 0 and after["capture_ms"] >= 0
            row = page.locator(".timing-row[data-event=action_screen]")
            for detail in ("Screen after action", "wait", "capture"):
                expect(row).to_contain_text(detail)
        assert page.locator("#chat").bounding_box()["height"] > 175
        page.locator("#mic").click()
        next_request = len(requests)
        question = "What is two plus two? Just the answer."
        page.locator("#question").fill(question)
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") in ("answer_done","error"),timeout=30000):
            page.locator("#send").click()
        assert not failures and len(page.evaluate("syntheticDisplay.clicks")) == 1
        assert len(transcripts) == 2 and transcripts[-1]["turn"] == 2
        check_first_request(2, question, requests[next_request], [e for e in events if e["turn"] == 2], automatic)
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
