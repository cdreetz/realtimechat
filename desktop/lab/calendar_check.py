"""Sol on Prime, a synthetic calendar, and a passive marker bridge. No mouse input."""
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from click_check import FIXTURE
from points_check import BASE, event


CALENDAR = """
  ctx.fillStyle = '#202432';
  ctx.fillRect(20, 20, 340, 335);
  ctx.fillStyle = '#ffffff';
  ctx.font = 'bold 22px sans-serif';
  ctx.fillText('DECEMBER', 190, 52);
  ctx.font = '18px sans-serif';
  [...'SMTWTFS'].forEach((day,i) => ctx.fillText(day, 58+44*i, 94));
  for (let i=1; i<=31; i++) {
    const x = 58 + 44*((i+1)%7), y = 134 + 44*Math.floor((i+1)/7);
    if (i===21) {
      ctx.beginPath();
      ctx.arc(x,y,20,0,Math.PI*2);
      ctx.strokeStyle = '#ff845f';
      ctx.lineWidth = 4;
      ctx.stroke();
    }
    ctx.fillText(String(i),x,y);
  }
  return canvas;
"""


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    results, errors, requests = [], [], []

    def receive(raw):
        msg = event(raw)
        if msg.get("type") == "tool_result":
            results.append(msg)
        elif msg.get("type") == "error":
            errors.append("gateway")
            print("Gateway error", msg.get("text", "")[:180], flush=True)
        elif msg.get("type") == "trace" and msg.get("kind") == "request":
            requests.append(msg["data"]["input"])

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720}, color_scheme="dark")
        screen = FIXTURE.split("window.WebSocket =")[0].replace("return canvas;", CALENDAR)
        page.add_init_script(screen + "fixture.surface='monitor';")
        page.on("pageerror", lambda _: errors.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value="gpt-6.2-sol")
        expect(page.locator("#models")).to_contain_text("gpt-6.2-sol")
        page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        for index, text in enumerate((
            "What date is circled in the calendar on the top left of my screen?",
            "Point to it without clicking.",
            "Can you point at it again?",
            "What is two plus five? Answer with the number only.",
        )):
            start = len(results)
            first = len(requests)
            page.locator("#question").fill(text)
            with ws.expect_event("framereceived", predicate=lambda raw:
                                 event(raw).get("type") in ("answer_done", "error"), timeout=45000):
                page.locator("#send").click()
            assert len(requests) > first
            if index == 3:
                # The first screenshot just expired at the default two-turn limit.
                items = requests[first]
                call = next(i for i in items if i.get("type") == "function_call")
                output = next(i for i in items if i.get("call_id") == call["call_id"]
                              and i.get("type") == "function_call_output")
                print("After screenshot eviction, retained call keys", sorted(call),
                      "result type", type(output["output"]).__name__, flush=True)
                assert "content" not in call and isinstance(output["output"], str)
            assert not errors
            expect(page.locator("#allowClicks")).not_to_be_checked()
            assert not page.evaluate("syntheticDisplay.clicks")
            calls = [r["tool"] for r in results[start:]]
            marks = page.evaluate("syntheticDisplay.marks")
            print("Turn", index + 1, calls, "markers", marks, flush=True)
            assert "click" not in calls
            if index == 0:
                assert "view_window" in calls and not marks
                expect(page.locator("#chat .assistant").last).to_contain_text("21")
                continue
            if index == 3:
                assert not calls and len(marks) == 2
                expect(page.locator("#chat .assistant").last).to_contain_text("7")
                print("Sol answered a fourth turn after screenshot expiry.")
                continue
            assert calls.count("show_click") == 1 and len(marks) == index
            marker = next(r for r in results[start:] if r["tool"] == "show_click")
            assert marker["result"]["surface"] == "desktop" and not marker["result"]["clicked"]
            x, y = marks[-1]
            assert (x*1.28 - 102)**2 + (y*.72 - 266)**2 <= 22**2, "Outside the circled date"
            expect(page.locator(".point-preview, .point-ring, .receipt[data-tool=show_click] img")).to_have_count(0)
            expect(page.locator(".receipt[data-tool=show_click]")).to_have_count(index)
        print("Both follow-ups independently marked the circled 21 with Allow clicks off.")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("calendar_check.py")]
        print("Calendar check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
