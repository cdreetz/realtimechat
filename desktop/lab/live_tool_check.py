"""Prime-only. The model, tool calls and browser are real. The monitor and mouse are synthetic."""
import json
import os
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from click_check import FIXTURE
from points_check import BASE, event


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    results, failures = [], []

    def receive(raw):
        message = event(raw)
        if message.get("type") == "tool_result":
            results.append(message)
            print(message["tool"], message["status"], flush=True)
        if message.get("type") == "error":
            failures.append(message["type"])

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(FIXTURE.split("window.WebSocket =")[0] + "fixture.surface='monitor';")
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value="gpt-6.2-sol")
        expect(page.locator("#models")).to_contain_text("gpt-6.2-sol")
        page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        page.locator("#allowClicks").check()
        expect(page.locator("#clickStatus")).to_contain_text("Clicks on")

        def ask(text):
            page.locator("#question").fill(text)
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=65000):
                page.locator("#send").click()
            assert not failures

        ask("Click the blue Save button on my screen once.")
        assert all(r["status"] == "ok" for r in results)
        assert [r["tool"] for r in results].count("click") == 1
        assert results[0]["tool"] == "view_window"
        click = next(r for r in results if r["tool"] == "click")
        assert click["result"]["clicked"] and click["result"]["input_posted"]
        coords = page.evaluate("syntheticDisplay.clicks")
        assert len(coords) == 1 and abs(coords[0][0]-800)<125 and abs(coords[0][1]-750)<90
        print("Sol selected the Save button within bounds", coords, flush=True)
        ask("Show me where Cancel is on that image. Just point, do not click.")
        if os.environ.get("RT_SCREENSHOT"):
            page.screenshot(path="/tmp/voice-point.png")
        assert page.evaluate("syntheticDisplay.clicks") == coords
        assert results[-1]["tool"] == "show_click" and results[-1]["status"] == "ok"
        expect(page.locator(".point-preview, .point-ring, .receipt[data-tool=show_click] img")).to_have_count(0)
        assert results[-1]["result"]["surface"] == "desktop"
        marks = page.evaluate("syntheticDisplay.marks")
        assert len(marks) == 1 and abs(marks[0][0]-200)<125 and abs(marks[0][1]-250)<90
        expect(page.locator(".receipt")).to_have_count(len(results))
        expect(page.locator(".receipt[data-tool=show_click]")).to_contain_text("Sent to shared display")
        expect(page.locator("#chat .trace:visible")).to_have_count(0)
        # A model may refresh its view after clicking. Every view must have
        # its own frame, and no other receipt may display a screenshot.
        captures = sum(r["tool"] == "view_window" for r in results)
        expect(page.locator("#chat .receipt[data-tool=view_window] img")).to_have_count(captures)
        expect(page.locator("#chat .receipt:not([data-tool=view_window]) img")).to_have_count(0)
        page.locator("#traceMode").click()
        calls = page.locator("#chat .trace[data-kind=tool_call]")
        receipts = page.locator("#chat .trace[data-kind=tool_result]")
        expect(calls).to_have_count(len(results))
        expect(receipts).to_have_count(len(results))
        for i, result in enumerate(results):
            expect(calls.nth(i).locator("summary strong")).to_contain_text(result["tool"])
            expect(calls.nth(i).locator("summary code")).to_be_visible()
            expect(receipts.nth(i).locator("summary code")).to_be_visible()
            assert json.loads(receipts.nth(i).locator("summary code").text_content()) == result["result"]
        screenshot = receipts.first.locator(".trace-frame")
        expect(screenshot).to_be_visible()
        assert screenshot.bounding_box()["width"] >= 260
        frame_id = screenshot.get_attribute("data-frame-id")
        retained = page.locator('#chat .trace[data-kind=request] .trace-inspect').filter(has_text="From turn 1")
        expect(retained.first).to_be_visible()
        assert retained.first.locator("img").get_attribute("data-frame-id") == frame_id
        assert retained.first.locator("img").get_attribute("src") == screenshot.get_attribute("src")
        print("Inline calls, receipts, large screenshot and follow-up JPEG verified.", flush=True)
        page.locator("#rawTrace").click()
        gallery = page.locator("#traceFrames img[data-frame-id='" + frame_id + "']")
        expect(gallery).to_be_visible()
        assert gallery.get_attribute("src") == screenshot.get_attribute("src")
        gallery.click()
        photo = page.locator("#inspectPhoto img")
        expect(photo).to_be_visible()
        photo.click()
        expect(photo).to_have_class("full-size")
        page.locator("#closePreview").click()
        menu = page.locator("#traceCalls")
        expect(menu.locator("option")).to_have_count(1 + 2 * len(results))
        menu.select_option(index=1)
        page.wait_for_function("""() => {
          const rect=document.querySelector('#traceJSON').getBoundingClientRect();
          const top=[...document.querySelectorAll('#traceJSON span')].find(el =>
            el.textContent.includes('"kind": "tool_call"')).getBoundingClientRect().top;
          return top >= rect.top && top < rect.bottom;
        }""", timeout=3000)
        raw = page.locator("#traceJSON").text_content()
        assert token not in raw and "data:image" not in raw
        entries = json.loads(raw)
        requests = [e["data"] for e in entries if e.get("kind") == "request"]
        assert all(r["model"] == "gpt-6.2-sol" for r in requests)
        items = requests[-1]["input"]
        assert any(m.get("type") == "function_call_output" and m["call_id"] == click["id"] for m in items)
        assert sum(i.get("role") == "user" for i in items) == 2
        assert re.search(r"\[image:\d+\]", raw)
        print("Follow-up show_click drew a marker without a second mouse call. Raw history matched.", flush=True)
        page.locator("#closeTrace").click()
        page.locator("#stopShare").click()
        expect(page.locator("#chat img.trace-frame")).to_have_count(0)
        expect(page.locator("#traceFrames img")).to_have_count(0)
        expect(calls).to_have_count(len(results))
        expect(receipts).to_have_count(len(results))
        page.locator("#rawTrace").click()
        assert json.loads(page.locator("#traceJSON").text_content()) == entries
        page.locator("#closeTrace").click()
        page.locator("#clearTrace").click()
        expect(calls).to_have_count(0)
        expect(page.locator("#traceCalls")).to_be_disabled()
        print("Gallery, zoom, jump, pixel revocation, trace preservation and manual clear passed.", flush=True)
        # Stop sharing expires all pixels immediately, including recent tool
        # images. Clear trace leaves the model's conversation in place.
        ask("What is six plus three? Reply with just the number.")
        expect(page.locator("#chat .assistant").last).to_contain_text("9")
        page.locator("#rawTrace").click()
        after = json.loads(page.locator("#traceJSON").text_content())
        replay = next(e["data"]["input"] for e in after if e.get("kind") == "request")
        saved_calls = [i for i in replay if i.get("type") == "function_call"]
        assert any(i["call_id"] == click["id"] for i in saved_calls)
        assert all("content" not in i for i in saved_calls)
        assert "[image:" not in json.dumps(replay)
        assert page.evaluate("syntheticDisplay.clicks") == coords
        print("Sol continued after sharing stopped with the tool history intact and no images.")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("live_tool_check.py")]
        print("Live tool check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
