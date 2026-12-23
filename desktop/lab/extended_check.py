"""Prime-only test. The shared monitor is different from the browser's monitor."""
from pathlib import Path
import traceback
from playwright.sync_api import expect, sync_playwright

from controls_check import BASE, CONTROLS


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1250, "height": 920},
                                screen={"width": 1512, "height": 982})
        errors = []
        page.on("pageerror", lambda _: errors.append("browser"))
        page.add_init_script(CONTROLS + """
          Object.defineProperty(window.screen, 'isExtended', {value:true});
          fixture.checks = [];
          fixture.nativeIndicator = true;
          const mock = window.fetch;
          window.fetch = async (url, init) => {
            if (String(url).endsWith('/mark') && fixture.noMatch && init.body.includes(" point ")) {
              return new Response("multiple_displays");
            }
            if (String(url).endsWith('/action')) {
              const line = init.body.split(" ").slice(2).join(" ");
              if (line.startsWith("authorize")) fixture.checks.push(line);
            }
            return mock(url,init);
          };
        """)
        page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        arm, clicks = page.locator("#allowControls"), page.locator("#allowClicks")
        share = page.locator("#share")

        def connected():
            page.wait_for_selector("#connection.ready", timeout=20000)
            expect(page.locator("#sync")).to_have_text("Applied")
            page.evaluate("syntheticDisplay.scripted=true")
            page.locator("#eachTurn").uncheck()

        def select(surface="monitor"):
            page.evaluate("v=>syntheticDisplay.surface=v", surface)
            share.click()
            expect(page.locator("#shareStatus")).to_contain_text("Sharing ")

        def send(kind, **kwargs):
            page.evaluate("msg=>syntheticDisplay.emit(msg)", dict(type=kind,**kwargs))

        def receipt(kind, identifier):
            r = page.wait_for_function(
                "([t,i])=>syntheticDisplay.receipts.find(m=>m.id===i && m.type===t)",
                arg=[kind,identifier], timeout=5000).json_value()
            assert not errors
            return r

        def frame(i):
            send("view_window", id=i, tool="view_window")
            assert receipt("frame", i)["ok"]

        connected()
        select()
        assert page.evaluate("syntheticDisplay.cursor") == ["screen 1280x720 begin"]
        expect(arm).to_be_enabled()
        expect(clicks).to_be_enabled()
        send("transcript", turn=1, text="Point to Save")
        frame(10)
        send("show_click", id=11, tool="show_click", frame_id=10, x=800,y=750)
        assert receipt("marker_result",11)["surface"] == "desktop"
        assert page.evaluate("syntheticDisplay.marks.at(-1)") == "screen 1280x720 point 800 750"
        expect(page.locator(".point-preview,.point-ring")).to_have_count(0)
        assert page.evaluate("syntheticDisplay.actions") == []
        page.evaluate("syntheticDisplay.noMatch=true")
        send("show_click", id=12, tool="show_click", frame_id=10, x=800,y=750)
        failed = receipt("marker_result",12)
        assert failed["reason"] == "multiple_displays" and "surface" not in failed
        expect(page.locator("#notice")).to_contain_text("display could not be identified")
        expect(page.locator(".point-preview,.point-ring")).to_have_count(0)
        page.evaluate("syntheticDisplay.noMatch=false")
        print("Passive pointing uses the capture dimensions. No click or marked screenshot.")

        clicks.click()
        expect(clicks).to_be_checked()
        frame(20)
        send("click", id=21, tool="click", frame_id=20,x=800,y=750)
        assert receipt("click_result",21)["ok"]
        assert page.evaluate("syntheticDisplay.actions.at(-1)") == dict(
            op="click",button="left",x=800,y=750,_screen=[1280,720])
        send("action_frame",id=21,explicit=False,delay_ms=0)
        assert not receipt("frame",21)["image"]
        send("action_frame",id=23,explicit=True,delay_ms=0)
        assert receipt("frame",23)["image"].startswith("/9j/")
        assert len(page.evaluate("syntheticDisplay.actions")) == 1
        send("action", id=22, tool="press",frame_id=20,args={"key":"a"})
        assert receipt("action_result",22)["error"] == "controls_not_enabled"
        send("answer_done")
        page.locator("#stopShare").click()
        assert page.evaluate("syntheticDisplay.cursor.at(-1)") == "screen 1280x720 end"
        expect(share).to_have_text("Share + clicks")
        select("window")
        expect(clicks).to_be_disabled()
        expect(arm).to_be_disabled()
        assert page.evaluate("syntheticDisplay.checks") == ["authorize 1280x720"]
        page.locator("#stopShare").click()
        select()
        expect(clicks).to_be_checked()
        expect(arm).not_to_be_checked()
        arm.click()
        expect(arm).to_be_checked()
        expect(clicks).not_to_be_checked()
        assert page.evaluate("syntheticDisplay.checks") == ["authorize 1280x720"] * 3
        send("transcript",turn=2,text="Move")
        frame(30)
        send("action",id=31,tool="move",frame_id=30,args={"x":5,"y":10})
        assert receipt("action_result",31)["ok"]
        assert page.evaluate("syntheticDisplay.actions.at(-1)") == dict(op="move",x=5,y=10,_screen=[1280,720])
        page.locator("#eachTurn").check()
        send("action_frame",id=32,explicit=False,stale=True,delay_ms=0)
        assert receipt("frame",32)["image"].startswith("/9j/")
        send("action_frame",id=31,explicit=True,delay_ms=600)
        page.locator("#stopShare").click()
        assert not receipt("frame",31)["image"]
        print("On-demand capture, fresh screen after rejected input and revocation during capture passed.")
        send("answer_done")
        page.locator("#stop").click()
        expect(share).to_have_text("Share + mouse & keyboard")
        expect(arm).not_to_be_checked()
        print("Clicks only cannot type. Window shares remain unarmed. Fresh grants verified.")

        page.reload()
        connected()
        assert page.evaluate("syntheticDisplay.checks") == []
        expect(share).to_have_text("Share + mouse & keyboard")
        select()
        expect(arm).to_be_checked()
        assert page.evaluate("syntheticDisplay.checks") == ["authorize 1280x720"]
        page.locator("#stopShare").click()
        page.evaluate("syntheticDisplay.ack='multiple_displays'")
        select()
        expect(page.locator("#controlsStatus")).to_contain_text("uniquely")
        expect(arm).not_to_be_checked()
        page.locator("#stopShare").click()
        page.locator("#forgetInput").click()
        expect(share).to_have_text("Share view")
        select()
        expect(arm).not_to_be_checked()
        expect(page.locator("#rememberInput")).not_to_be_checked()
        assert page.evaluate("syntheticDisplay.checks") == ["authorize 1280x720"] * 2
        assert not errors
        print("Remembered choice survived reload. Ambiguity blocked. Forget controls worked.")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as err:
        print(type(err).__name__,[f.lineno for f in traceback.extract_tb(err.__traceback__) if f.filename == __file__])
        raise SystemExit(1)
