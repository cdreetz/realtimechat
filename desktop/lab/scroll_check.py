"""Real model and isolated Chromium wheel events. No Mac input or screen."""
import base64
import io
import os
import re
import traceback
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from click_check import FIXTURE
from points_check import BASE, event

MODEL = os.getenv("RT_BENCH_MODEL", "gpt-6.2-sol")
PROMPT = "Scroll down inside the menu to show me more choices."
COLORS = ["#b51c39", "#f57918", "#f6cb21", "#87ba2e", "#08664b",
          "#0ec5c8", "#2254c7", "#6a359e", "#ee6fa2", "#324154"]
CHOICES = ["Cherry","Orange","Lemon","Lime","Pine","Aqua","Ocean","Violet","Rose","Slate"]
MENU = """
<style>
body { margin:0; background:#e6eaf2; font:bold 44px sans-serif; color:#192941 }
aside { position:absolute; left:100px; top:310px }
main { position:absolute; left:660px; top:60px; background:#192941; color:white;
       width:520px; text-align:center; line-height:100px }
section { margin:0 6px 20px; height:480px; overflow-y:scroll; background:white; color:#192941 }
section::-webkit-scrollbar { width:22px; background:#becbe2 }
section::-webkit-scrollbar-thumb { background:#2154bf }
div { line-height:120px; text-align:left }
b { display:inline-block; vertical-align:middle; width:80px; height:110px; margin:0 60px 0 24px }
</style><aside>Choose a theme</aside><main>Color menu<section>
""" + "".join(f'<div><b style="background:{color}"></b>{label}</div>'
              for color,label in zip(COLORS,CHOICES)) + "</section></main>"
DISPLAY = FIXTURE.split("window.WebSocket =")[0].replace(
    "return canvas;", "canvas.getContext('2d').drawImage(fixture.initial,0,0); return canvas;"
) + """
fixture.surface = 'monitor';
fixture.actions = [];
fixture.paint = async raw => {
  const image = new Image();
  image.src = "data:image/png;base64," + raw;
  await image.decode();
  if (!fixture.canvas) fixture.initial = image;
  else {
    fixture.canvas.getContext("2d").drawImage(image,0,0);
    fixture.track.requestFrame?.();
  }
};
window.voiceLabControlsStatus = async () => 'ready';
window.voiceLabClick = async () => { fixture.actions.push({op:'click'}); return 'invalid_arguments'; };
window.voiceLabAction = async a => {
  if (['release','reset'].includes(a.op)) return 'released';
  fixture.actions.push(a);
  if (!['move','scroll'].includes(a.op)) return 'invalid_arguments';
  const png = await window.menuInput(a);
  if (png) await fixture.paint(png);
  return 'posted';
};
"""


def check_swatch(jpeg, offset):
    # Sample a visible row center in the actual outgoing JPEG, at any scale.
    index = (offset + 119) // 120
    y = 220 + 120*index - offset
    with Image.open(io.BytesIO(base64.b64decode(jpeg, validate=True))) as image:
        pixel = image.getpixel((round(image.width*730/1280), round(image.height*y/720)))
        assert all(abs(a-b) < 18 for a, b in zip(pixel, bytes.fromhex(COLORS[index][1:])))


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-f]{64}", token)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        menu = browser.new_page(viewport={"width":1280,"height":720})
        menu.set_content(MENU)
        offset = "document.querySelector('section').scrollTop"
        # A wheel sent outside the menu must have no effect.
        menu.mouse.move(100,300)
        menu.mouse.wheel(0,300)
        menu.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        assert menu.evaluate(offset) == 0

        def png():
            return base64.b64encode(menu.screenshot()).decode()

        def deliver(a):
            if a["op"] == "move":
                menu.mouse.move(a["x"] * 1.28, a["y"] * .72)
            elif a["op"] == "scroll":
                menu.mouse.wheel(a.get("dx",0), -a["dy"])
                menu.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
                return png()

        page.expose_function("menuInput",deliver)
        page.add_init_script(DISPLAY)
        sent, received, errors = [], [], []
        page.on("pageerror", lambda _: errors.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framesent", lambda raw: sent.append(event(raw)))
        ws.on("framereceived", lambda raw: received.append(event(raw)))
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value=MODEL)
        expect(page.locator("#models")).to_contain_text(MODEL)
        expect(page.locator("#eachTurn")).to_be_checked()
        page.evaluate("raw => syntheticDisplay.paint(raw)",png())
        page.locator("#share").click()
        expect(page.locator("#shareStatus")).to_contain_text("Sharing screen · every turn")
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()
        page.locator("#question").fill(PROMPT)
        with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                             in ("answer_done", "error"), timeout=90000):
            page.locator("#send").click()

        actions, first = page.evaluate("syntheticDisplay.actions"), menu.evaluate(offset)
        print(MODEL, "input", actions, "Chromium menu scrollTop", first, flush=True)
        if first == 0 or errors:
            for msg in received:
                if msg.get("kind") in ("response","tool_call","tool_result") or msg.get("type") == "error":
                    print(str(msg)[:660])
        assert not errors and not any(m.get("type") == "error" for m in received)
        assert len(actions) >= 2 and all(a["op"] == "move" for a in actions[:-1])
        assert actions[-1]["op"] == "scroll" and actions[-1]["dy"] < 0 and first > 0
        assert first == min(720, -actions[-1]["dy"])
        expect(page.locator(".receipt").filter(has_text="Scroll ↓").first).to_contain_text(
            f"↓ {-actions[-1]['dy']} px")
        user, = [m for m in sent if m.get("type") == "text"]
        assert user["text"] == PROMPT
        check_swatch(user["capture"]["image"], 0)
        results = [m for m in received if m.get("type") == "tool_result"]
        assert all(m["status"] == "ok" for m in results)
        receipt, = [m for m in results if m["tool"] in ("scroll", "action") and m.get("image")]
        frame, = [m for m in sent if m.get("type") == "frame" and f"[image:{m['id']}]" == receipt["image"]]
        check_swatch(frame["image"], first)
        # The next provider request must include this frame on the tool output.
        request = next(m["data"] for m in received[received.index(receipt)+1:] if m.get("kind") == "request")
        output, = [m for m in request.get("input", request.get("messages"))
                   if (m.get("type") == "function_call_output" or m.get("role") == "tool")
                   and m.get("call_id", m.get("tool_call_id")) == receipt["id"]]
        parts = output.get("output", output.get("content"))
        assert [p["image_url"] if p["type"] == "input_image" else p["image_url"]["url"]
                for p in parts if "image_url" in p] == [receipt["image"]]
        print("Verified menu scroll and fresh provider image", receipt["image"], flush=True)
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("scroll_check.py")]
        print("Scroll check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
