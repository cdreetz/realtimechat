"""Prime browser + provider navigation test. All shared pixels and input are synthetic."""
import base64
import io
import json
import os
import re
import secrets
import traceback
from pathlib import Path
from time import monotonic

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from click_check import FIXTURE
from points_check import BASE, event, select_model
from qwen_contract import PICKER, V3, client_calls, wire_model

MODEL = os.getenv("RT_BENCH_MODEL", "gpt-6.2-sol")
PROMPT = "Go to the Prime Intellect blog page and tell me the verification word there."
# Each page has a different header. Check the actual transmitted JPEGs, since a
# new frame ID alone doesn't prove the browser waited for the page to change.
HEADERS = ["#173566", "#734228", "#146246"]
DISPLAY = FIXTURE.split("window.WebSocket =")[0].replace(
    "return canvas;", "render(canvas, 0); return canvas;"
).replace("canvas.captureStream(10)", "canvas.captureStream(60)") + """
fixture.surface = 'monitor';
fixture.stage = 0;
fixture.other = [];
const links = [[80, 160, 480, 144, 'Prime Intellect'], [800, 450, 320, 140, 'Blog']];
function render(canvas, stage) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#f6f7fa';
  ctx.fillRect(0, 0, 1280, 720);
  ctx.fillStyle = HEADERS[stage];
  ctx.fillRect(0, 0, 1280, 100);
  ctx.fillStyle = 'white';
  ctx.font = 'bold 40px sans-serif';
  ctx.fillText(['Directory', 'Prime Intellect', 'Prime Intellect Blog'][stage], 640, 50);
  if (stage === 2) {
    ctx.fillStyle = '#151e31';
    ctx.fillText('Verification word', 640, 270);
    ctx.font = 'bold 86px sans-serif';
    ctx.fillText(WORD, 640, 390);
    return;
  }
  const [x, y, w, h, title] = links[stage];
  ctx.fillStyle = '#164dd3';
  ctx.fillRect(x,y,w,h);
  ctx.fillStyle = 'white';
  ctx.font = 'bold 48px sans-serif';
  ctx.fillText(title, x + w/2, y + h/2);
}
window.voiceLabClick = async (x, y) => {
  const [left, top, w, h] = links[fixture.stage] || [];
  const px = x * 1.28, py = y * 0.72;
  const hit = !fixture.loading && px >= left && px < left+w && py >= top && py < top+h;
  fixture.clicks.push({stage:fixture.stage,x,y,hit});
  if (hit) {
    fixture.loading = true;
    // Return "posted" before navigation, just like the real native helper.
    setTimeout(() => {
      render(fixture.canvas, ++fixture.stage);
      fixture.track.requestFrame?.();
      fixture.loading = false;
    }, fixture.stage === 0 ? 65 : 340);
  }
  return 'posted';
};
window.voiceLabControlsStatus = async () => 'ready';
window.voiceLabAction = async a => {
  if (a.op === 'reset' || a.op === 'release') return 'released';
  if (a.op === 'click' && (!a.button || a.button === 'left')) return window.voiceLabClick(a.x,a.y);
  fixture.other.push(a.op);
  return 'invalid_arguments';
};
"""


def verify_request(request, initial, results):
    """Both provider formats must carry the original user and matching tool outputs."""
    assert request["model"] == wire_model(MODEL)
    items = request.get("input", request.get("messages"))
    user, = [m["content"] for m in items if m.get("role") == "user"]
    expired = MODEL.startswith("Qwen/") and len(results) >= 2
    if expired:
        assert user == PROMPT
    else:
        assert [p["text"] for p in user if "text" in p] == [PROMPT]

    def images(parts):
        return [p["image_url"] if p["type"] == "input_image" else p["image_url"]["url"]
                for p in parts if "image_url" in p]

    if not expired:
        assert images(user) == [initial]
    calls, outputs = [], []
    for item in items:
        if item.get("type") == "function_call":
            calls.append((item["call_id"], item["name"]))
        elif item.get("type") == "function_call_output":
            outputs.append((item["call_id"], images(item["output"])))
        elif item.get("role") == "assistant":
            calls.extend((c["id"], c["function"]["name"]) for c in item.get("tool_calls", []))
        elif item.get("role") == "tool":
            outputs.append((item["tool_call_id"], images(item["content"])))
    assert calls == [(r["id"], r["tool"]) for r in results]
    assert outputs == [(r["id"], [r["image"]]) for r in results]


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    word = secrets.choice("ACORN ANCHOR BAMBOO BREEZE CANYON CEDAR COMET CORAL DAWN EMBER "
                          "FALCON FERN FROST GARDEN GLACIER HARBOR JUNIPER LANTERN MAPLE "
                          "MEADOW OCEAN ORBIT ORCHID PEACH PEBBLE PLANET RAVEN RIVER "
                          "ROBIN SUNSET TIMBER VELVET WILLOW WINTER ZEBRA".split())
    incoming, outgoing, errors = [], [], []

    def receive(raw):
        msg = event(raw)
        if msg.get("type") == "timing" and "engine" in msg:
            print("Navigation model round", msg["round"], "at", msg["ms"], "ms", msg["engine"], flush=True)
        if msg.get("type") == "trace" and msg.get("kind") == "tool_call":
            print("Navigation call", msg["data"], flush=True)
        if msg.get("type") == "tool_result":
            print("receipt", msg["tool"], msg["status"], msg.get("image"), flush=True)
            print("Navigation steps", msg["result"].get("steps", []), flush=True)
        if msg.get("type") == "timing" and msg.get("event") == "action_screen":
            print("Screen change", msg.get("settle_ms"), msg.get("settle_reason"), flush=True)
        if msg.get("type") == "error":
            errors.append("server error")
        if msg.get("type") in ("transcript", "trace", "tool_result", "click", "action", "answer_done", "timing"):
            incoming.append(msg)

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(DISPLAY.replace("HEADERS", json.dumps(HEADERS)).replace("WORD", json.dumps(word)))
        page.on("pageerror", lambda _: errors.append("browser error"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        ws.on("framesent", lambda raw: outgoing.append(event(raw)))
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page, MODEL)
        expect(page.locator("#eachTurn")).to_be_checked()
        page.locator("#share").click()
        expect(page.locator("#shareStatus")).to_contain_text("Sharing screen · every turn")
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()
        page.locator("#question").fill(PROMPT)
        start = monotonic()
        with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                             in ("answer_done", "error"), timeout=90000):
            page.locator("#send").click()

        clicks = page.evaluate("syntheticDisplay.clicks")
        print(MODEL, "turn_ms", round((monotonic()-start)*1000), "clicks", clicks, flush=True)
        assert not errors
        assert [(c["stage"], c["hit"]) for c in clicks] == [(0, True), (1, True)]
        assert page.evaluate("syntheticDisplay.stage === 2 && !syntheticDisplay.other.length")
        assert [m["text"] for m in outgoing if m.get("type") == "text"] == [PROMPT]

        def messages(kind):
            return [m for m in incoming if m["type"] == kind]

        transcript, = messages("transcript")
        assert transcript["text"] == PROMPT and len(messages("answer_done")) == 1
        turn = transcript["turn"]
        initial = f"[image:{turn}]"
        results = messages("tool_result")
        assert len(results) == len({r["id"] for r in results}) == 2
        for name in ("tool_dispatch", "action_screen"):
            events = [m for m in messages("timing") if m["event"] == name]
            assert [(m["turn"], m["call_id"]) for m in events] == [(turn, r["id"]) for r in results]
        for r in results:
            assert r["tool"] in ("click","action") and r["status"] == "ok"
            assert r["result"]["input_posted"]
            if r["tool"] == "action":
                steps = r["result"]["steps"]
                # This task needs fresh pixels, never a hard-coded sleep.
                assert not any(s["op"] in ("sleep", "wait") for s in steps), steps
                assert [(s["op"], s["status"]) for s in steps if s["op"] == "click"] == [("click","posted")]
                if steps[-1]["op"] == "get_screen":
                    assert steps[-1]["status"] == "captured"
            else:
                assert r["result"]["clicked"]
            assert re.fullmatch(r"\[image:\d+\]", r["image"])
        assert len({initial, results[0]["image"], results[1]["image"]}) == 3
        inputs = [m for m in incoming if m["type"] in ("click","action")]
        assert [f"[image:{m['frame_id']}]" for m in inputs] == [initial, results[0]["image"]]

        traces = [m for m in messages("trace") if m.get("stage") == "chat"]
        assert [m["kind"] for m in traces if m["kind"] != "attachment"] == (
            ["request", "response", "tool_call", "tool_result"] * 2 + ["request", "response"])
        for i, data in enumerate(m["data"] for m in traces if m["kind"] == "request"):
            verify_request(data, initial, results[:i])
        assert [m["data"] for m in traces if m["kind"] == "tool_result"] == [
            {k: v for k, v in r.items() if k != "type"} for r in results]
        assert [(m["data"]["id"], m["data"]["name"]) for m in traces if m["kind"] == "tool_call"] == [
            (r["id"], r["tool"]) for r in results]
        if V3 and MODEL == PICKER:
            replies = [m["data"] for m in traces if m["kind"] == "response"]
            assert [c["id"] for r in replies for c in client_calls(r)] == [r["id"] for r in results]
            assert all(r["model"] == wire_model(MODEL) for r in replies)
        final = traces[-1]["data"]
        text = final.get("content") or "".join(p["text"] for m in final.get("output", [])
                                              if m.get("role") == "assistant"
                                              for p in m["content"] if p["type"] == "output_text")
        assert re.search(r"\b" + word + r"\b", text, re.I)

        frames = [image for m in outgoing if (image := m.get("image") or (m.get("capture") or {}).get("image"))]
        assert len(frames) == 3
        for encoded, header in zip(frames, HEADERS):
            with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as img:
                color = img.convert("RGB").getpixel((20, 20))
                assert all(abs(a-b) < 15 for a, b in zip(color, bytes.fromhex(header[1:])))
        expect(page.locator("#chat .assistant span").last).to_contain_text(re.compile(r"\b" + word + r"\b", re.I))
        expect(page.locator("#chat .trace[data-kind=tool_result]")).to_have_count(2)
        expect(page.locator("#chat .turn-photo")).to_have_count(1)
        print("Verified one user turn, two delayed navigations, three distinct screens and", word, flush=True)
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("navigation_check.py")]
        print("Navigation failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
