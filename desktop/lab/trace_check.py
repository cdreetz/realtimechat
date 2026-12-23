"""Prime browser regression for single-model chat, image history and trace controls."""
import base64
import json
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from points_check import BASE, DISPLAY, event
from chat_check import images, validate_request
from qwen_contract import PICKER, V3, client_calls, wire_model

CHAT = "#chat .trace[data-stage=chat]"
QUESTIONS = [
    "Read the label of the lower left button in this attached screenshot.",
    "What color was that button?",
    "Take a fresh screenshot with view_window. What color is the center circle now?",
    "What is eight plus six? Say just the number.",
]


def setting(page, key):
    control = page.locator("#setting-" + key)
    expect(control).to_have_count(1)
    if not control.is_visible():
        page.locator("#tune details").filter(has=control).locator("summary").click()
    expect(control).to_be_visible()
    return control


def number(page, key, value):
    control = setting(page, key)
    field = page.locator(f'#tune .row:has(label[for="setting-{key}"]) input[type=number]')
    field.fill(str(value))
    field.press("Tab")
    expect(control).to_have_value(str(value))


def raw_trace(row, kind):
    expect(row).to_be_visible()
    row.locator("summary strong").click()
    pre = row.locator("pre")
    expect(pre).to_be_visible()
    text = pre.text_content()
    assert not re.search(r"data:image/|/9j/|[A-Za-z0-9+/]{512,}", text)
    msg = json.loads(text)
    assert msg["type"] == "trace" and msg["kind"] == kind
    row.locator("summary strong").click()
    return msg["data"]


def raw_dialog(page, token, received_traces):
    page.locator("#rawTrace").click()
    dialog = page.locator("#traceDialog")
    expect(dialog).to_be_visible()
    pre = dialog.locator("#traceJSON")
    expect(pre).to_be_visible()
    text = pre.text_content()
    assert token not in text and not re.search(r"data:image/|/9j/|[A-Za-z0-9+/]{512,}", text)
    entries = json.loads(text)
    assert isinstance(entries, list)
    turns = [e for e in entries if e["type"] == "transcript"]
    assert [e["text"] for e in turns] == page.locator("#chat .user span").all_text_contents()
    assert [t["text"] for t in turns] == QUESTIONS
    answers = [e["text"] for e in entries if e["type"] == "assistant"]
    assert answers == page.locator("#chat .assistant span").all_text_contents()
    contexts = [e for e in entries if e["type"] == "context"]
    assert [c["turn"] for c in contexts] == [t["turn"] for t in turns]
    assert [c["sharing"] for c in contexts] == [False, False, True, True]
    settings = contexts[-1]["settings"]
    assert settings["screenshot_history"] == 2
    assert settings["maxImageEdge"] == 1024 and settings["traceImages"] == 0
    raw = [e for e in entries if e["type"] == "trace"]
    assert raw == received_traces
    assert raw == [json.loads(row) for row in page.locator(CHAT + " pre").all_text_contents()]
    assert all(t["stage"] == "chat" for t in raw)
    if V3:
        replies = [t["data"] for t in raw if t["kind"] == "response"]
        assert replies and all(r["model"] == wire_model(PICKER) for r in replies)
        assert all(r["usage"]["prompt_tokens"] > 0 and r["timings"]["ttft_ms"] >= 0 for r in replies)
        aliases = [c["id"] for r in replies for c in client_calls(r)]
        assert aliases == [t["data"]["id"] for t in raw if t["kind"] == "tool_result"]
    tools = None
    seen = []
    for entry in entries:
        if entry["type"] == "transcript":
            seen.append(entry["text"])
        if entry["type"] == "trace" and entry["kind"] == "request":
            validate_request(entry["data"], seen, tools)
            tools = entry["data"]["tools"]
    assert "[image:" in text
    status = dialog.locator("#traceStatus")
    expect(status).to_contain_text(f"Latest turn {turns[-1]['turn']}")
    expect(status).to_contain_text(f"{len(entries)} events")
    pre.select_text()
    assert pre.evaluate("el => getComputedStyle(el).userSelect === 'text' && window.getSelection().toString().includes('[image:')")
    pre.evaluate("el => { window.getSelection().removeAllRanges(); el.scrollTop = 0 }")
    dialog.locator("#traceLatest").click()
    page.wait_for_function("document.getElementById('traceJSON').scrollTop > 0")
    dialog.locator("#closeTrace").click()
    expect(dialog).to_be_hidden()
    print("Selectable raw JSON matched the chat events and settings. Latest turn navigation passed.", flush=True)


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    requests, frames, failures, received_traces = [], [], [], []

    def sent(raw):
        msg = event(raw)
        if msg.get("type") == "frame":
            frames.append((msg["id"], msg.get("reused_from"), bool(msg.get("image"))))

    def received(raw):
        msg = event(raw)
        kind = msg.get("type")
        if kind == "view_window":
            requests.append(msg["id"])
        elif kind == "trace":
            received_traces.append(msg)
        elif kind == "error":
            failures.append(kind)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        page.add_init_script(DISPLAY)
        page.on("pageerror", lambda _: failures.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framesent", sent)
        ws.on("framereceived", received)
        page.wait_for_selector("#connection.ready", timeout=20000)
        sync = page.locator("#sync")
        expect(sync).to_have_text("Applied")
        page.locator("#traceMode").click()

        def ask(text):
            page.locator("#question").fill(text)
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=45000):
                page.locator("#send").click()
            assert not failures

        history = setting(page, "screenshot_history")
        expect(history).to_have_value("2")
        number(page, "maxImageEdge", 1024)
        number(page, "traceImages", 2)
        assert page.evaluate("syntheticDisplay.calls") == 0
        wide = base64.b64decode(page.evaluate("syntheticDisplay.wide()"))
        page.locator("#file").set_input_files({"name": "wide.png", "mimeType": "image/png", "buffer": wide})
        page.locator("#use").click()
        expect(page.locator("#imageLabel")).to_contain_text("next question")
        ask(QUESTIONS[0])
        cards = page.locator(CHAT + "[data-kind=request]").filter(has=page.locator("img.trace-frame"))
        expect(cards).to_have_count(1)
        uploaded = raw_trace(cards.first, "request")
        original = [url for m in uploaded["messages"] if m["role"] == "user" for url in images(m)]
        assert len(original) == 1
        photo = cards.first.locator("img.trace-frame")
        expect(photo).to_be_visible()
        assert original == [f"[image:{photo.get_attribute('data-frame-id')}]"]
        assert photo.evaluate("async img => {await img.decode(); return [img.naturalWidth,img.naturalHeight]}") == [1024, 576]
        cards.first.locator(".trace-inspect").click()
        expect(page.locator("#inspectView #inspectPhoto img")).to_be_visible()
        page.locator("#closePreview").click()
        expect(page.locator("#inspectPhoto img")).to_have_count(0)
        ask(QUESTIONS[1])
        expect(cards).to_have_count(2)
        expect(cards.last.locator(".trace-inspect")).to_contain_text("From turn 1")
        assert cards.last.locator("img.trace-frame").get_attribute("src") == photo.get_attribute("src")
        followup = [event["data"] for event in received_traces if event["kind"] == "request"][-1]
        assert [url for m in followup["messages"] for url in images(m)] == original
        assert not requests and not frames
        print("Inspected one 1024px upload. Follow-up shows the same image from turn 1.", flush=True)

        page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        expect(page.locator("#shareStatus")).to_contain_text("Sharing window on request")
        ask(QUESTIONS[2])
        assert requests and frames == [(identifier, None, True) for identifier in requests]
        expect(page.locator("#traceFrames img")).to_have_count(2)
        call = raw_trace(page.locator(CHAT + "[data-kind=tool_call]").last, "tool_call")
        result = raw_trace(page.locator(CHAT + "[data-kind=tool_result]").last, "tool_result")
        assert call["name"] == result["tool"] == "view_window"
        assert "arguments" in call and result["status"] == "ok"
        current = raw_trace(cards.last, "request")
        fresh = [url for m in current["messages"] if m["role"] == "tool" for url in images(m)]
        assert fresh and not set(fresh).intersection(original)
        frame_id = cards.last.locator("img.trace-frame").first.get_attribute("data-frame-id")
        assert f"[image:{frame_id}]" in fresh
        number(page, "traceImages", 1)
        expect(page.locator("#traceFrames img")).to_have_count(1)
        assert set(page.locator("#chat img.trace-frame").evaluate_all("imgs=>imgs.map(i=>i.dataset.frameId)")) == {frame_id}
        number(page, "traceImages", 0)
        expect(page.locator("#chat img.trace-frame")).to_have_count(0)
        ask(QUESTIONS[3])
        # The heading badge ends in "calls" and is adjacent to the answer in textContent.
        expect(page.locator("#chat .assistant span").last).to_contain_text(re.compile(r"\b(14|fourteen)\b", re.I))
        expect(page.locator("#chat img.trace-frame")).to_have_count(0)
        print("New view returned a distinct tool image. Trace previews changed 2 → 1 → 0.", flush=True)
        raw_dialog(page, token, received_traces)
        page.locator("#clearTrace").click()
        expect(page.locator("#chat .trace")).to_have_count(0)
        expect(page.locator("#clearTrace")).to_be_hidden()
        page.locator("#rawTrace").click()
        assert json.loads(page.locator("#traceJSON").text_content()) == []
        page.locator("#closeTrace").click()
        expect(page.locator("#chat .user")).to_have_count(len(QUESTIONS))
        page.locator("#stopShare").click()
        page.wait_for_function("syntheticDisplay.track.readyState === 'ended'")
        assert not failures and page.evaluate("syntheticDisplay.calls") == 1
        browser.close()
        print("Clearing trace preserved chat and left an empty raw history.")


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        # Never print private links, frame data, or browser exception strings.
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("trace_check.py")]
        print("Trace check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
