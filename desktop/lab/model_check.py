"""Prime-only browser test for switching providers. Uses synthetic screens and typed questions."""
import base64
import json
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from chat_check import MODEL, TOOLS, validate_request
from points_check import BASE, DISPLAY, event
from qwen_contract import wire_model

SOL = "gpt-6.2-sol"
ASTRA = "gpt-6.3-astra"
IMAGE = re.compile(r"\[image:\d+\]")


def images(parts):
    refs = [p["image_url"] for p in parts if p["type"] == "input_image"]
    assert all(IMAGE.fullmatch(ref) for ref in refs)
    return refs


def check_fresh_request(body, model, question):
    assert body["model"] == wire_model(model)
    if model == MODEL:
        validate_request(body, [question], None)
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert "[image:" not in json.dumps(body)
        return []
    assert not body.get("previous_response_id") and not body.get("conversation")
    assert {t["name"] for t in body["tools"] if t["type"] == "function"} == TOOLS
    items = body["input"]
    assert [m.get("role") for m in items] in (["user"], ["system", "user"], ["developer", "user"])
    parts = items[-1]["content"]
    if isinstance(parts, str):
        assert parts == question
        return []
    assert [p["text"] for p in parts if p["type"] == "input_text"] == [question]
    return images(parts)


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    traces, errors, frames = [], [], []

    def received(raw):
        message = event(raw)
        if message.get("type") == "trace":
            traces.append(message)
        elif message.get("type") == "error":
            errors.append("server")

    def sent(raw):
        message = event(raw)
        if message.get("type") in ("image", "frame") and message.get("image"):
            frames.append((message["type"], message.get("id")))

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.add_init_script(DISPLAY)
        page.on("pageerror", lambda _: errors.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", received)
        ws.on("framesent", sent)
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        picker = page.locator("#chatModel")
        expect(picker).to_have_value(MODEL)

        def switch(model):
            expect(picker).to_be_enabled(timeout=30000)
            with ws.expect_event("framereceived", predicate=lambda raw:
                                 event(raw).get("type") in ("model", "error")) as ack:
                picker.select_option(value=model)
            assert event(ack.value).get("model") == model and not event(ack.value).get("error")
            expect(picker).to_have_value(model)
            assert not errors

        def ask(model, question):
            start = len(traces)
            page.locator("#question").fill(question)
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=95000):
                page.locator("#send").click()
            assert not errors
            requests = [t["data"] for t in traces[start:] if t["kind"] == "request"]
            assert requests and all(r["model"] == wire_model(model) for r in requests)
            return requests, check_fresh_request(requests[0], model, question)

        ask(MODEL, "What is three plus four? Reply with just the number.")
        switch(SOL)
        page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        expect(page.locator("#shareStatus")).to_contain_text("Sharing window on request")
        requests, refs = ask(SOL, "Call view_window once to take a new screenshot. "
                             "What color is the large circle in the center? Say only the color.")
        assert not refs and len(requests) == 2
        assert requests[0]["tools"] == requests[1]["tools"]
        items = requests[1]["input"]
        calls = [m for m in items if m.get("type") == "function_call"]
        results = [m for m in items if m.get("type") == "function_call_output"]
        assert len(calls) == len(results) == 1 and calls[0]["name"] == "view_window"
        assert calls[0]["call_id"] == results[0]["call_id"]
        assert len(frames) == 1 and frames[0][0] == "frame"
        frame = f"[image:{frames[0][1]}]"
        assert images(results[0]["output"]) == [frame]
        answer = page.locator("#chat .assistant span").last
        expect(answer).to_contain_text(re.compile(r"\bgreen\b", re.I))
        print("Sol received one matched tool image and identified green.", flush=True)

        switch(ASTRA)
        page.wait_for_function("syntheticDisplay.track.readyState === 'ended'")
        expect(page.locator("#share")).to_be_visible()
        wide = base64.b64decode(page.evaluate("syntheticDisplay.wide()"))
        page.locator("#file").set_input_files({"name": "wide.png", "mimeType": "image/png", "buffer": wide})
        page.locator("#use").click()
        expect(page.locator("#imageLabel")).to_contain_text("next question")
        requests, refs = ask(ASTRA, "Read the lower left button in the attached image. Say just its label.")
        assert len(requests) == len(refs) == 1 and frame not in refs
        assert len(frames) == 2 and frames[1][0] == "image"
        expect(answer).to_contain_text(re.compile(r"\bcancel\b", re.I))
        print("Astra received the upload and read Cancel. The previous share ended.", flush=True)

        switch(MODEL)
        ask(MODEL, "What is eight plus six? Reply with just the number.")
        page.locator("#rawTrace").click()
        pre = page.locator("#traceJSON")
        expect(pre).to_be_visible()
        text = pre.text_content()
        assert token not in text and not re.search(r"data:image/|/9j/|sk-[A-Za-z0-9_-]{20,}", text)
        assert frame in text and refs[0] in text
        assert [m for m in json.loads(text) if m["type"] == "trace"] == traces
        assert not errors and page.evaluate("syntheticDisplay.calls") == 1
        browser.close()
        print("All four conversations started fresh. Raw trace matches every event with redacted images.")


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("model_check.py")]
        print("Model check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
