"""Prime browser regression. Scripted frames and input, no model or real desktop."""
import base64
import io
from pathlib import Path
import traceback

from PIL import Image
from playwright.sync_api import expect, sync_playwright

from window_check import BASE, DESKTOP


def color(receipt, expected):
    with Image.open(io.BytesIO(base64.b64decode(receipt["image"], validate=True))) as image:
        rgb = image.getpixel((image.width // 4, image.height // 2))
        assert max(abs(a - b) for a, b in zip(expected, rgb)) < 12, rgb


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(DESKTOP)
        errors = []
        page.on("pageerror", lambda _: errors.append("browser"))
        page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        page.evaluate("syntheticDisplay.scripted = true")
        page.locator("#eachTurn").check()
        page.locator("#share").click()
        page.locator("#allowControls").click()
        page.locator("#allowWindows").click()
        expect(page.locator("#allowWindows")).to_be_checked()

        def send(kind, **data):
            page.evaluate("m => syntheticDisplay.emit(m)", dict(type=kind, **data))

        def receipt(kind, identifier):
            value = page.wait_for_function(
                "([type,id]) => syntheticDisplay.receipts.find(m => m.type===type && m.id===id)",
                arg=[kind, identifier], timeout=4000).json_value()
            assert not errors, errors
            return value

        def place(identifier, frame_id):
            send("action", id=identifier, tool="set_window_frame", frame_id=frame_id,
                 args=dict(window_id=31, x=500, y=0, width=500, height=1000))
            assert receipt("action_result", identifier)["ok"]

        def observe(identifier, verified, budget=600):
            send("action_frame", id=identifier, delay_ms=budget, explicit=False,
                 stale=False, window_verified=verified)
            result = receipt("frame", identifier)
            print(identifier, result["settle_reason"], round(result["settle_ms"]), "ms", flush=True)
            return result

        send("transcript", turn=1, text="Arrange the windows.")
        send("view_window", id=10, tool="view_window")
        assert receipt("frame", 10)["ok"]
        place(11, 10)
        # The new screenshot must show the uncovered Codex window.
        color(observe(11, True), (34, 44, 56))
        # The same layout has no new pixels. Native verification and a newly
        # presented video frame should avoid exhausting the 600 ms budget.
        place(12, 11)
        still = observe(12, True)
        assert still["settle_reason"] == "window_frame" and still["settle_ms"] < 500
        color(still, (34, 44, 56))
        # Merely reporting success through the local bridge isn't sufficient.
        place(13, 12)
        assert observe(13, False, 300)["settle_reason"] == "budget"
        # A misattributed verification flag must never shorten a click wait.
        send("click", id=14, tool="click", frame_id=13, x=250, y=500)
        assert receipt("click_result", 14)["ok"]
        page.evaluate("""() => {
          setTimeout(() => {
            const ctx = syntheticDisplay.canvas.getContext("2d");
            ctx.fillStyle = "#c81e3c";
            ctx.fillRect(0,0,1280,720);
            syntheticDisplay.track.requestFrame?.();
          }, 340);
        }""")
        navigated = observe(14, True, 900)
        color(navigated, (200, 30, 60))
        assert navigated["settle_ms"] >= 300 and navigated["settle_reason"] != "window_frame"
        # Revoking access during observation must withhold the frame.
        place(15, 14)
        page.evaluate("""() => {
          syntheticDisplay.emit({type:"action_frame", id:15, delay_ms:600, window_verified:true});
          document.getElementById("stopShare").click();
        }""")
        assert not receipt("frame", 15)["image"]
        actions = page.evaluate("syntheticDisplay.actions.map(a=>a.op)")
        assert actions.count("click") == 1 and actions.count("set_window_frame") == 4
        browser.close()
        print("Verified layout, delayed navigation, revocation and input counts passed.")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print("Failure", type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                                              if f.filename == __file__])
        raise SystemExit(1)
