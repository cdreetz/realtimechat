"""Prime-only. The model, tool calls and browser are real. The monitor and mouse are synthetic."""
import json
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
        assert page.evaluate("syntheticDisplay.clicks") == coords
        assert results[-1]["tool"] == "show_click" and results[-1]["status"] == "ok"
        expect(page.locator(".point-ring")).to_be_visible()
        page.locator("#rawTrace").click()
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
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("live_tool_check.py")]
        print("Live tool check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
