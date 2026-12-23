"""Prime Chromium regression for one model action containing many ordered steps.

Use the real Voice Lab handshake, a synthetic monitor and an in-memory Mac helper.
No microphone, native input, real screenshot or model request is needed.
"""
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from controls_check import BASE, CONTROLS


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.add_init_script(CONTROLS)
        page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        # The fake helper records an action before reading fixture.failure.
        # This lets step 1 succeed and step 2 fail in one browser request.
        page.evaluate("""() => {
          const f = syntheticDisplay;
          f.scripted = true;
          Object.defineProperty(f, "failure", {
            get: () => f.failAt === f.actions.length ? "input_busy" : null
          });
        }""")
        arm = page.locator("#allowControls")
        page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        expect(page.locator("#shareStatus")).to_contain_text("Sharing screen")
        expect(arm).not_to_be_checked()
        source, seq = 100, 200

        def emit(kind, **data):
            page.evaluate("m => syntheticDisplay.emit(m)", {"type": kind, **data})

        def receipt(kind, identifier):
            result = page.wait_for_function(
                "([type,id]) => syntheticDisplay.receipts.find(m => m.type===type && m.id===id)",
                arg=[kind, identifier], timeout=5000).json_value()
            assert not errors, errors
            return result

        def frame():
            nonlocal source
            source += 1
            emit("view_window", tool="view_window", id=source)
            assert receipt("frame", source)["ok"]

        def start(commands, fail_at=0):
            nonlocal seq
            seq += 1
            page.evaluate("""n => {
              syntheticDisplay.actions.length = 0;
              syntheticDisplay.failAt = n;
            }""", fail_at)
            emit("action", tool="action", id=seq, frame_id=source, args={"commands": commands})

        def finish(error=None, failed_step=None):
            reply = receipt("action_result", seq)
            assert reply["ok"] is (error is None) and reply.get("error") == error, reply
            if not error:
                assert reply["status"] == "completed", reply
            if failed_step is not None:
                assert reply["failed_step"] == failed_step, reply
            for step in reply["steps"]:
                assert isinstance(step["ms"], (int, float)) and step["ms"] >= 0, step
            return reply["steps"]

        def posted():
            return page.evaluate("syntheticDisplay.actions")

        def blocked(commands, error, failed_step=None):
            start(commands)
            assert finish(error, failed_step) == [] and posted() == [], (commands, posted())
            assert page.evaluate("syntheticDisplay.clicks.length") == 0

        def toggle(tool):
            page.locator("#setting-" + tool + "_enabled").evaluate("el => el.click()")

        hold = dict(op="hold", key="cmd")
        hotkey = dict(op="hotkey", modifiers=["cmd"], key="tab")
        press = dict(op="press", key="a")
        release = dict(op="release")
        text = dict(op="text", text="Café 東京 🎤\n")
        click = dict(op="click", x=800, y=750, button="left")
        emit("transcript", turn=1, source="typed", text="Try the input sequence.")
        frame()
        blocked([hold, press, release], "controls_not_enabled")
        blocked([hotkey], "controls_not_enabled")
        clicks = page.locator("#allowClicks")
        clicks.click()
        expect(clicks).to_be_checked()
        frame()
        blocked([click, click], "fresh_screenshot_required", 2)
        blocked([click, press], "controls_not_enabled", 2)
        clicks.click()
        expect(clicks).not_to_be_checked()
        arm.click()
        expect(arm).to_be_checked()
        blocked([hold], "fresh_screenshot_required")
        frame()
        toggle("action")
        blocked([press], "tool_disabled")
        toggle("action")
        toggle("press")
        blocked([hold, press, release], "tool_disabled", 2)
        blocked([hotkey], "tool_disabled", 1)
        toggle("press")
        for disabled in ("hold", "hotkey"):
            toggle(disabled)
            blocked([text, hotkey], "tool_disabled", 2)
            if disabled == "hotkey":
                blocked([hold, press, release], "tool_disabled", 2)
                blocked([hold, dict(op="hold", key="tab"), release], "tool_disabled", 2)
            toggle(disabled)
        blocked([text, hold], "hold_requires_release_in_same_action", 2)
        blocked([hold, dict(op="release", key="shift")], "hold_requires_release_in_same_action", 1)
        blocked([hold, dict(op="release", button="left")], "hold_requires_release_in_same_action", 1)
        blocked([hold, hold, release], "invalid_arguments", 2)
        blocked([hold, hotkey, release], "invalid_arguments", 2)
        blocked([dict(op="drag"), hotkey, release], "invalid_arguments", 2)
        for invalid in (dict(hotkey, modifiers=[]), dict(hotkey, modifiers=["ctrl", "ctrl"]),
                        dict(hotkey, modifiers=["cmd", "t"]), dict(hotkey, key="option"),
                        dict(hotkey, key="cmd+w"), dict(hotkey, key="f13")):
            blocked([text, invalid], "invalid_arguments", 2)
        start([hotkey, dict(op="press", key="f3")])
        assert [s["op"] for s in finish()] == ["hotkey", "press"]
        assert posted() == [hotkey, dict(op="press", key="f3")]
        print("Only complete shortcuts posted. Unbalanced holds and invalid chords blocked before any step.")
        wheel = dict(op="scroll",x=715,y=535,dy=-300)
        toggle("move")
        blocked([press,wheel], "tool_disabled", 2)
        toggle("move")
        blocked([dict(op="drag"),wheel], "input_busy", 2)
        start([wheel])
        assert len(finish()) == 1
        assert posted() == [dict(op="move",x=715,y=535),dict(op="scroll",dy=-300)]
        same = dict(op="move",x=715,y=535)
        other = dict(op="move",x=640,y=535)
        start([same, wheel])
        assert len(finish()) == 2
        assert posted() == [same, dict(op="scroll",dy=-300)]
        start([other, wheel])
        assert len(finish()) == 2
        assert posted() == [other, same, dict(op="scroll",dy=-300)]
        start([same, dict(op="sleep",ms=60), wheel])
        assert len(finish()) == 3
        assert posted() == [same, same, dict(op="scroll",dy=-300)]
        start([wheel],fail_at=1)
        finish("input_busy",1)
        assert posted() == [dict(op="move",x=715,y=535)]
        drag = dict(op="drag", x=800,y=750,to_x=800,to_y=700)
        gesture = [dict(op="drag",x=800,y=750,button="left"),
                   dict(op="move",x=800,y=700),dict(op="release",button="left")]
        toggle("move")
        blocked([press,drag], "tool_disabled", 2)
        toggle("move")
        blocked([press,dict(drag,to_y=1001)], "invalid_arguments", 2)
        blocked([dict(op="drag"),drag], "input_busy", 2)
        start([drag],fail_at=2)
        finish("input_busy",1)
        assert posted() == gesture
        start([drag])
        assert len(finish()) == 1
        assert posted() == gesture
        print("Destination drag rejects invalid steps upfront and releases on both failed and successful moves.")
        blocked([], "invalid_arguments")
        blocked([press] * 17, "invalid_arguments")
        blocked([hold, dict(op="sleep", ms=5001), dict(op="sleep", ms=5000)], "invalid_arguments", 3)
        # The absolute deadline passes during sleep. Preflight must reach the
        # malformed third step without counting that delay twice or waiting.
        blocked([dict(op="sleep", ms=8000), dict(op="wait", timestamp=page.evaluate("Date.now() + 6000")),
                 dict(op="move", x=-1, y=10)], "invalid_arguments", 3)
        blocked([hold, dict(op="action", commands=[click])], "invalid_arguments")
        blocked([hold, dict(op="move", x=-1, y=10)], "invalid_arguments")
        page.evaluate("syntheticDisplay.offset += 13000")
        blocked([hold, press, release], "fresh_screenshot_required")
        print("Disabled controls, individual tool switches, sequence limits and stale frames blocked before any input.")

        frame()
        commands = [
            dict(op="wait", timestamp=page.evaluate("Date.now() + 100")),
            hold, press, release, text,
            dict(op="sleep", ms=40),
            dict(op="move", x=120, y=300),
            dict(op="drag", button="middle"),
            dict(op="move", x=400, y=600),
            dict(op="release", button="middle"),
            dict(op="scroll", dy=45, dx=-15),
            dict(op="press", key="page down"),
            dict(op="draw", commands="text1 red 30 80,24: Café ☕"),
            dict(op="draw", commands="clear"),
            click, dict(op="click", x=200, y=250, button="right"),
        ]
        start(commands)
        steps = finish()
        statuses = {"draw": "drawn", "release": "released", "sleep": "waited", "wait": "waited"}
        assert [(s["op"], s["status"]) for s in steps] == [
            (c["op"], statuses.get(c["op"], "posted")) for c in commands
        ], steps
        assert steps[5]["ms"] >= 30, steps[5]
        expected = [dict(c, width=1280, height=720) if c["op"] == "draw" else c
                    for c in commands if c["op"] not in ("sleep", "wait")]
        assert posted() == expected, posted()
        assert page.evaluate("syntheticDisplay.clicks") == []
        page.wait_for_function("() => syntheticDisplay.marks.at(-1) === '200 250'")
        start([text, hold, press, release])
        finish()
        assert posted() == [text, hold, press, release]
        blocked([text, dict(op="move", x=100, y=200)], "fresh_screenshot_required", 2)
        blocked([click], "fresh_screenshot_required")
        print("16 ordered steps returned one receipt with timings. UTF-8, drag, chords, waits, drawing and clicks passed.")

        frame()
        page.evaluate("syntheticDisplay.marks = []")
        start([dict(op="drag", x=800, y=750), dict(op="sleep", ms=140),
               dict(op="move", x=400, y=600), release])
        finish()
        page.wait_for_function("() => syntheticDisplay.marks.at(-1) === 'hide'")
        assert page.evaluate("syntheticDisplay.marks") == ["800 750", "400 600", "hide"]

        # A blocked click can draw an X, never the confirmed click pulse.
        frame()
        page.evaluate("syntheticDisplay.marks = []; syntheticDisplay.blocked = []")
        start([click], fail_at=1)
        finish("input_busy", 1)
        assert page.evaluate("syntheticDisplay.blocked") == ["blocked 800 750"]
        frame()
        page.evaluate("syntheticDisplay.nativeIndicator = true")
        start([click, dict(op="sleep", ms=120)])
        finish()
        assert page.evaluate("syntheticDisplay.marks") == []
        page.evaluate("syntheticDisplay.nativeIndicator = false; syntheticDisplay.markerError = true")
        frame()
        start([click, dict(op="sleep", ms=120)])
        finish()
        assert posted() == [click] and page.evaluate("syntheticDisplay.marks") == ["800 750"]
        page.evaluate("syntheticDisplay.markerError = false")
        print("Drag position, release, native deduplication and failed marker isolation passed.")

        frame()
        start([click, text], fail_at=2)
        finish("input_busy", 2)
        blocked([text], "fresh_screenshot_required")

        frame()
        start([hold, press, release, text, click], fail_at=2)
        steps = finish("input_busy", 2)
        assert [(s["op"], s["status"]) for s in steps] == [("hold", "posted"), ("press", "failed")], steps
        assert steps[1]["error"] == "input_busy", steps
        assert posted() == [hold, press, release], posted()
        print("The failed press released Command without posting any suffix or retry.")

        frame()
        start([hold, dict(op="sleep", ms=800), release, text, click])
        page.wait_for_function("syntheticDisplay.actions[0]?.op === 'hold'")
        page.locator("#stop").click()
        steps = finish("click_cancelled", 2)
        assert [s["op"] for s in steps] == ["hold", "sleep"], steps
        assert steps[1]["status"] == "failed" and steps[1]["error"] == "click_cancelled", steps
        expect(arm).not_to_be_checked()
        expect(page.locator("#sharing")).to_be_hidden()
        # Cross the original timer deadline to catch late steps or duplicate replies.
        page.evaluate("() => new Promise(resolve => setTimeout(resolve, 850))")
        assert posted() == [hold, dict(op="reset")], posted()
        assert page.evaluate("""() => {
          const ids = syntheticDisplay.receipts.filter(r => r.type === 'action_result').map(r => r.id);
          return ids.length === new Set(ids).size && syntheticDisplay.clicks.length === 0;
        }""")
        assert not errors, errors
        print("Stop during sleep reset the helper and cancelled the remaining steps. No native input was sent.")
        browser.close()


if __name__ == "__main__":
    run()
