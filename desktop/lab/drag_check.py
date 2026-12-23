"""Real provider with two synthetic windows. Never touches the Mac or a real display."""
import base64
import io
import os
import traceback
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from click_check import FIXTURE
from points_check import BASE, event

MODEL = os.getenv("RT_BENCH_MODEL", "Qwen/Qwen4-35B-A3B")
PROMPT = "Can you move the real-time swarm window? Can you pull it up just a tiny bit?"
DISPLAY = FIXTURE.split("window.WebSocket =")[0].replace(
    "return canvas;", "render(canvas); return canvas;") + """
fixture.surface = 'monitor';
fixture.actions = [];
fixture.x = 92;
fixture.y = 230;
fixture.annotation = true;
function render(canvas) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#6785ac'; ctx.fillRect(0,0,1280,720);
  function panel(x,y,title,bar,body) {
    ctx.fillStyle = body; ctx.fillRect(x,y,520,394);
    ctx.fillStyle = bar; ctx.fillRect(x,y,520,65);
    for (const [i,color] of ['#ff6058','#ffbd44','#00ca4e'].entries()) {
      ctx.fillStyle = color;
      ctx.beginPath();ctx.arc(x+24+i*28,y+32,9,0,2*Math.PI);ctx.fill();
    }
    ctx.fillStyle = '#fff';ctx.font = 'bold 26px sans-serif';
    ctx.fillText(title,x+270,y+32);
  }
  panel(695,94,'Voice Lab','#16201d','#20302e');
  panel(fixture.x,fixture.y,'realtime swarm','#36354e','#191826');
  if (fixture.annotation) {
    ctx.strokeStyle='#df616f';ctx.lineWidth=8;
    ctx.beginPath();ctx.arc(940,330,80,0,2*Math.PI);ctx.stroke();
  }
}
window.voiceLabControlsStatus = async () => 'ready';
window.voiceLabClick = async () => 'invalid_arguments';
window.voiceLabAction = async a => {
  fixture.actions.push(a);
  const px = Math.floor(a.x*1.28), py = Math.floor(a.y*.72);
  if (a.op === 'draw') {
    if (a.commands.trim() !== 'clear') return 'invalid_arguments';
    fixture.annotation = false;
  } else if (a.op === 'drag') {
    if (a.button && a.button !== 'left') return 'invalid_arguments';
    if (px>=fixture.x+100 && px<fixture.x+520 && py>=fixture.y && py<fixture.y+65)
      fixture.grab = [px-fixture.x,py-fixture.y];
  } else if (a.op === 'move') {
    if (fixture.grab) {
      fixture.x = px-fixture.grab[0];
      fixture.y = py-fixture.grab[1];
    }
  } else if (a.op === 'release' || a.op === 'reset') {
    fixture.grab = null;
    return 'released';
  } else return 'invalid_arguments';
  render(fixture.canvas);
  fixture.track.requestFrame?.();
  return a.op === 'draw' ? 'drawn' : 'posted';
};
"""


def run():
    token = (Path.home()/".rt-lab-token").read_text().strip()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width":1280,"height":900},screen={"width":1280,"height":720})
        drag_only = os.getenv("RT_DRAG_ONLY") == "1"
        page.add_init_script(DISPLAY + ("\nfixture.annotation = false;" if drag_only else ""))
        incoming, outgoing, errors = [], [], []
        page.on("pageerror",lambda _:errors.append("page error"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived",lambda raw:incoming.append(event(raw)))
        ws.on("framesent",lambda raw:outgoing.append(event(raw)))
        page.wait_for_selector("#connection.ready",timeout=20000)
        page.locator("#chatModel").select_option(value=MODEL)
        expect(page.locator("#models")).to_contain_text(MODEL)
        page.locator("#share").click()
        expect(page.locator("#shareStatus")).to_contain_text("Sharing screen")
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()

        def ask(prompt):
            incoming.clear()
            outgoing.clear()
            page.evaluate("syntheticDisplay.actions = []")
            page.locator("#question").fill(prompt)
            with ws.expect_event("framereceived",predicate=lambda raw:event(raw).get("type") in
                                 ("answer_done","error"),timeout=45000):
                page.locator("#send").click()
            for m in incoming:
                if m.get("kind") == "tool_call":
                    print(m["data"]["name"],m["data"]["arguments"],flush=True)
                if m.get("type") == "error":
                    print(m["text"],flush=True)
            print("spoken text candidate", "".join(m["text"] for m in incoming if m.get("type")=="delta")[:220])
            print("dispatch",page.evaluate("syntheticDisplay.actions"),flush=True)
            assert not errors and not any(m.get("type")=="error" for m in incoming)

        if not drag_only:
            ask("Use draw to clear the screen annotation.")
            assert not page.evaluate("syntheticDisplay.annotation")
        ask(PROMPT)
        actions, x,y,held = page.evaluate("[syntheticDisplay.actions, syntheticDisplay.x, syntheticDisplay.y, !!syntheticDisplay.grab]")
        print("window moved by",x-92,y-230,"held",held,flush=True)
        assert not held and abs(x-92)<30 and 130<=y<230
        assert [a["op"] for a in actions] == ["drag","move","release"]
        results = [m for m in incoming if m.get("type")=="tool_result" and m.get("image")]
        receipt = next(m for m in results if m["tool"] in ("action","drag","release"))
        frame = next(m for m in outgoing if m.get("type")=="frame" and f"[image:{m['id']}]"==receipt["image"])
        with Image.open(io.BytesIO(base64.b64decode(frame["image"]))) as image:
            pixel = image.getpixel((round((x+132)*image.width/1280), round((y+4)*image.height/720)))
            assert all(abs(a-b)<18 for a,b in zip(pixel,(54,53,78))), pixel
        request = next(m["data"] for m in incoming[incoming.index(receipt)+1:] if m.get("kind")=="request")
        assert receipt["image"] in str(request.get("messages",request.get("input")))
        print(MODEL,"released and returned a fresh view of moved window")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print("Failure", type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                                              if f.filename == __file__])
        raise SystemExit(1)
