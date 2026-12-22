"""Prime-only browser click regression. Real lab handshake, scripted tool events, no native input."""
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from points_check import BASE, DISPLAY


# Select Sol on the real socket. After selection, inject deterministic model
# events and keep the browser's replies in memory. No real screens or model calls.
FIXTURE = DISPLAY.replace("displaySurface: 'window'", "displaySurface: fixture.surface") + """
fixture.receipts = [];
fixture.clicks = [];
fixture.marks = [];
fixture.offset = 0;
const now = performance.now.bind(performance);
performance.now = () => now() + fixture.offset;
window.voiceLabClickStatus = async () => 'ready';
window.voiceLabClick = async (x, y) => {
  fixture.clicks.push([x, y]);
  return 'posted';
};
window.voiceLabPointer = (x, y) => {
  if (Number.isInteger(x)) fixture.marks.push([x, y]);
};
window.WebSocket = class extends WebSocket {
  constructor(...args) {
    super(...args);
    fixture.emit = msg => this.dispatchEvent(new MessageEvent('message', {data:JSON.stringify(msg)}));
  }
  send(raw) {
    if (!fixture.scripted) return super.send(raw);
    const {type,id,ok,image} = JSON.parse(raw);
    fixture.receipts.push({type,id,ok:image ? image.startsWith('/9j/') : ok});
  }
};
"""


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda _: errors.append("browser"))
        page.add_init_script(FIXTURE)
        page.goto(BASE + "/#" + token)
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        page.locator("#chatModel").select_option(value="gpt-6.2-sol")
        expect(page.locator("#models")).to_contain_text("gpt-6.2-sol")
        page.evaluate("syntheticDisplay.scripted = true")
        arm = page.locator("#allowClicks")
        status = page.locator("#clickStatus")

        def share(surface, label):
            page.evaluate("v => syntheticDisplay.surface = v", surface)
            page.locator("#share").click()
            expect(page.locator("#shareStatus")).to_contain_text("Sharing " + label)
            expect(arm).not_to_be_checked()

        def emit(kind, **kw):
            page.evaluate("m => syntheticDisplay.emit(m)", {"type": kind, **kw})

        def receipt(kind, identifier, ok):
            result = page.wait_for_function(
                "([type,id]) => syntheticDisplay.receipts.find(m => m.type===type && m.id===id)",
                arg=[kind, identifier], timeout=5000).json_value()
            assert result["ok"] is ok
            assert not errors

        def frame(identifier):
            emit("view_window", id=identifier, tool="view_window")
            receipt("frame", identifier, True)

        def click(identifier, source, allowed=False):
            before = page.evaluate("syntheticDisplay.clicks.length")
            emit("click", id=identifier, frame_id=source, tool="click", x=800, y=750, label="Save")
            receipt("click_result", identifier, allowed)
            assert page.evaluate("syntheticDisplay.clicks.length") == before + int(allowed)

        def begin(turn):
            emit("transcript", turn=turn, source="typed", text="Click Save.")

        for turn, (surface, label) in enumerate([("browser", "tab"), ("window", "window")], 1):
            share(surface, label)
            assert not arm.is_visible() or not arm.is_enabled()
            begin(turn)
            frame(turn * 10)
            click(turn * 10 + 1, turn * 10)
            emit("answer_done")
            page.locator("#stopShare").click()
        print("Tab and window captures rejected click requests.", flush=True)

        share("monitor", "screen")
        begin(3)
        frame(30)
        click(31, 30)
        emit("answer_done")
        page.evaluate("window.voiceLabClickStatus = async () => 'accessibility_denied'")
        arm.click()
        expect(status).to_contain_text("~/Applications/Voice Lab Clicks.app")
        expect(arm).not_to_be_checked()
        expect(arm).to_be_enabled()
        assert page.evaluate("syntheticDisplay.clicks") == []
        page.evaluate("window.voiceLabClickStatus = async () => 'ready'")
        arm.click()
        expect(status).to_contain_text("Clicks on")
        print("Permission denial names Voice Lab Clicks.app. The next user toggle arms the same share.", flush=True)
        expect(arm).to_be_checked()
        begin(4)
        click(40, 30)
        frame(41)
        emit("show_click", id=42, frame_id=41, tool="show_click", x=800, y=750, label="Save")
        receipt("marker_result", 42, True)
        expect(page.locator(".point-ring").last).to_be_visible()
        assert page.evaluate("syntheticDisplay.clicks") == []
        assert page.evaluate("syntheticDisplay.marks") == [[800, 750]]
        frame(43)
        page.evaluate("syntheticDisplay.offset += 13000")
        click(44, 43)
        frame(45)
        click(46, 45, True)
        click(49, 45)  # A posted click consumes the frame even within the same turn.
        assert page.evaluate("syntheticDisplay.clicks") == [[800, 750]]
        print("Unarmed and stale clicks blocked. Show Click drew a marker. One fresh click posted to the mock.", flush=True)
        frame(47)
        page.locator("#stopShare").click()
        page.wait_for_function("syntheticDisplay.track.readyState === 'ended'")
        click(48, 47)
        emit("answer_done")
        share("monitor", "screen")
        begin(5)
        frame(50)
        click(51, 50)
        assert page.evaluate("syntheticDisplay.clicks") == [[800, 750]]
        assert not errors
        browser.close()
        print("Revocation blocked further clicks and a new monitor share started disarmed.")


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("click_check.py")]
        print("Click check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
