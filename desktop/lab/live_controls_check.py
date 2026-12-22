"""Prime browser + provider smoke test. Only generated pixels and a fake Mac bridge."""
import os
import re
import traceback
from pathlib import Path
from time import monotonic

from playwright.sync_api import expect, sync_playwright

from controls_check import BASE, CONTROLS
from points_check import event

MODEL = os.getenv("RT_BENCH_MODEL", "gpt-6.2-sol")


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-f]{64}", token)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(CONTROLS)
        seen, errors = [], []
        page.on("pageerror", lambda _: errors.append("browser error"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        ws = opened.value

        def observe(raw):
            data = event(raw)
            kind = data.get("type")
            if kind == "error":
                errors.append("server error")
            if kind == "tool_result":
                seen.append((data["tool"], data["status"]))
                print(*seen[-1], flush=True)

        ws.on("framereceived", observe)
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value=MODEL)
        expect(page.locator("#models")).to_contain_text(MODEL)
        page.locator("#eachTurn").check()
        page.locator("#share").click()
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()

        def ask(prompt, expected):
            seen.clear()
            page.evaluate("syntheticDisplay.actions = []")
            page.locator("#question").fill(prompt)
            start = monotonic()
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=65000):
                page.locator("#send").click()
            assert not errors, errors
            assert all(status == "ok" for _, status in seen), seen
            assert [name for name, _ in seen if name != "view_window"] == expected, seen
            actions = page.evaluate("syntheticDisplay.actions")
            assert [a["op"] for a in actions] == [n for n in expected if n not in ("sleep", "wait")]
            print(MODEL, *expected, "turn_ms", round((monotonic()-start)*1000), flush=True)
            return actions

        actions = ask("Move the pointer to x=500 y=500, then scroll up exactly 120 pixels. "
                      "Use move then scroll, no clicks.", ["move", "scroll"])
        assert actions[0]["x"] == actions[0]["y"] == 500 and actions[1]["dy"] == 120
        actions = ask("Use draw to annotate this screen with the exact drawing command "
                      "'pen red 6 30,30 110,110'. Just draw, don't click.", ["draw"])
        assert "pen" in actions[0]["commands"] and actions[0]["width"] > 0 and actions[0]["height"] > 0
        actions = ask("Press Shift+Tab once on this computer. Use hold shift, press tab and release.",
                      ["hold", "press", "release"])
        assert [a["key"].lower() for a in actions[:2]] == ["shift", "tab"]
        expect(page.locator("#chat .receipt[data-tool=hold]")).to_have_count(1)
        print("Verified real tool calls against synthetic Mac bridge", MODEL, flush=True)
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        # Browser diagnostics can include private launch URLs.
        print("Failure", type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                                              if f.filename == __file__])
        raise SystemExit(1)
