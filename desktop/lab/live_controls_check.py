"""Prime browser + provider smoke test. Only generated pixels and a fake Mac bridge."""
import os
import re
import traceback
from pathlib import Path
from time import monotonic

from playwright.sync_api import expect, sync_playwright

from controls_check import BASE, CONTROLS
from points_check import event, select_model

MODEL = os.getenv("RT_BENCH_MODEL", "gpt-6.2-sol")


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-f]{64}", token)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(CONTROLS)
        seen, errors, batches, dispatches = [], [], [], []
        choices = []
        page.on("pageerror", lambda err: (errors.append("browser error"), print("Browser",type(err).__name__,flush=True)))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        ws = opened.value

        def observe(raw):
            data = event(raw)
            kind = data.get("type")
            if kind == "error":
                errors.append("server error")
                print("Gateway",str(data.get("text",""))[:160],flush=True)
            if kind == "trace" and data.get("kind") == "request" and data.get("stage") == "chat":
                choices.append(data["data"].get("tool_choice"))
            if kind == "trace" and data.get("kind") == "response" and data.get("stage") == "chat":
                print("Synthetic calls", str(data["data"].get("tool_calls", []))[:450], flush=True)
            if kind == "action" and data.get("tool") == "action":
                dispatches.append(data)
            if kind == "timing" and data.get("tool") == "action" and data["event"] == "tool_result":
                print("action browser_ms", data.get("local_ms"), "server_elapsed_ms", data.get("ms"), flush=True)
            if kind == "tool_result":
                if data["tool"] == "action":
                    batches.append(data["result"])
                seen.append((data["tool"], data["status"]))
                print(*seen[-1], flush=True)

        ws.on("framereceived", observe)
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page, MODEL)
        page.locator("#eachTurn").check()
        page.locator("#share").click()
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()

        def ask(prompt, expected, single=False, bridge=None):
            choices.clear()
            seen.clear()
            batches.clear()
            dispatches.clear()
            page.evaluate("syntheticDisplay.actions = []")
            page.locator("#question").fill(prompt)
            start = monotonic()
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=65000):
                page.locator("#send").click()
            assert not errors, errors
            assert all(status == "ok" for _, status in seen), seen
            calls = [name for name, _ in seen if name != "view_window"]
            if single:
                assert calls == ["action"] and len(dispatches) == 1, calls
            expanded = []
            results = iter(batches)
            for name in calls:
                if name == "action":
                    item = next(results)
                    assert item["completed"] == len(item["steps"])
                    assert all(step["ms"] >= 0 for step in item["steps"])
                    expanded.extend(step["op"] for step in item["steps"])
                else:
                    expanded.append(name)
            actions = page.evaluate("syntheticDisplay.actions")
            print("model steps", dispatches[0]["args"] if dispatches else expanded, "bridge", actions, flush=True)
            assert expanded == expected, expanded
            assert [a["op"] for a in actions] == (bridge or [n for n in expected if n not in ("sleep", "wait")])
            print(MODEL, *expected, "turn_ms", round((monotonic()-start)*1000), flush=True)
            return actions

        if os.getenv("RT_CLICK_TYPE") == "1":
            def rounds(n):
                page.locator("#setting-max_tool_rounds").evaluate(
                    "(el,n) => { el.value = n; el.dispatchEvent(new Event('input')); }", n)
                expect(page.locator("#sync")).to_have_text("Applied")

            rounds(2)
            actions = ask("Call click at x=273 y=690. Wait for the tool result. If posted, "
                          "then call text with exactly HELLO. Use the two individual tools, "
                          "no action batch, no other tools or screenshots.", ["click", "text"])
            assert actions[1]["text"] == "HELLO"
            assert seen == [("click", "ok"), ("text", "ok")], seen
            print("Click then type choices", choices)
            assert choices in (["auto", "auto", "none"], ["auto", "auto"]), choices
            rounds(1)
            actions = ask("Use one action tool call to click x=273 y=690 then type exactly WORLD.",
                          ["click", "text"], single=True)
            assert actions[1]["text"] == "WORLD"
            assert choices == ["auto", "none"], choices
            expect(page.locator("#chat")).to_contain_text("The final reply is text only.")
            print("Verified click and type at both round limits", MODEL, flush=True)
            browser.close()
            return

        actions = ask("Use one action tool call to hold Shift, press Tab and release, in that order.",
                      ["hold", "press", "release"], single=True)
        assert [a["key"].lower() for a in actions[:2]] == ["shift", "tab"]
        expect(page.locator("#chat .receipt[data-tool=action]")).to_have_count(1)
        actions = ask("Switch applications with Command-Tab in one hotkey. No other actions.", ["hotkey"])
        assert actions[0]["modifiers"] == ["cmd"] and actions[0]["key"].lower() == "tab"
        actions = ask("Move the pointer to x=500 y=500, then scroll up exactly 120 pixels. "
                      "Use move then scroll, no clicks.", ["move", "scroll"])
        assert actions[0]["x"] == actions[0]["y"] == 500 and actions[1]["dy"] == 120
        actions = ask("Use draw to annotate this screen with the exact drawing command "
                      "'pen red 6 30,30 110,110'. Just draw, don't click.", ["draw"])
        assert "pen" in actions[0]["commands"] and actions[0]["width"] > 0 and actions[0]["height"] > 0
        actions = ask("Use one action call with one drag step to drag the left mouse button "
                      "from x=500 y=500 to x=540 y=550.", ["drag"], single=True,
                      bridge=["drag", "move", "release"])
        gesture, = dispatches[0]["args"]["commands"]
        assert (gesture["x"],gesture["y"],gesture["to_x"],gesture["to_y"]) == (500,500,540,550)
        assert actions[0]["button"] == actions[2]["button"] == "left"
        assert actions[0]["x"] == actions[0]["y"] == 500
        assert actions[1]["x"] == 540 and actions[1]["y"] == 550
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
