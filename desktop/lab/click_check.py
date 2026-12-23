"""Prime-only browser click regression. Real lab handshake, scripted tool events, no native input."""
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from points_check import BASE, DISPLAY


# Select Sol on the real socket. After selection, inject deterministic model
# events and keep the browser's replies in memory. No real screens or model calls.
FIXTURE = DISPLAY.replace("displaySurface: 'window'", "displaySurface: fixture.surface").replace(
    "const canvas = draw(1);", "const canvas = fixture.canvas = draw(1);"
) + """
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
window.voiceLabPointer = async (x, y) => {
  if (!Number.isInteger(x)) return;
  fixture.marks.push([x, y]);
  if (fixture.hold) return new Promise(resolve => fixture.deliver = resolve);
  return fixture.ack || "sent";
};
window.WebSocket = class extends WebSocket {
  constructor(...args) {
    super(...args);
    fixture.emit = msg => this.dispatchEvent(new MessageEvent('message', {data:JSON.stringify(msg)}));
  }
  send(raw) {
    if (!fixture.scripted) return super.send(raw);
    const {type,id,ok,image,surface,reason,capture,turn,each_turn} = JSON.parse(raw);
    fixture.receipts.push({type,id,...(surface === undefined ? {} : {surface}),reason,turn,each_turn,tag:capture?.tag,
      attached:capture?.image?.startsWith('/9j/') ?? false,ok:image ? image.startsWith('/9j/') : ok});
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
            page.locator("#eachTurn").uncheck()
            page.locator("#share").click()
            expect(page.locator("#shareStatus")).to_contain_text("Sharing " + label)
            expect(arm).not_to_be_checked()

        def emit(message_type, **kw):
            page.evaluate("m => syntheticDisplay.emit(m)", {"type": message_type, **kw})

        def receipt(kind, identifier, ok):
            result = page.wait_for_function(
                "([type,id]) => syntheticDisplay.receipts.find(m => m.type===type && m.id===id)",
                arg=[kind, identifier], timeout=5000).json_value()
            assert result["ok"] is ok
            if kind == "marker_result":
                if ok:
                    assert result["surface"] == "desktop"
                else:
                    assert "surface" not in result
                expect(page.locator(".point-preview, .point-ring, .receipt[data-tool=show_click] img")).to_have_count(0)
            assert not errors
            return result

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
            emit("show_click", id=turn*10+2, frame_id=turn*10, tool="show_click", x=800, y=750)
            result = receipt("marker_result", turn*10+2, False)
            assert result["reason"] == "monitor_required"
            assert page.evaluate("syntheticDisplay.marks") == []
            click(turn * 10 + 1, turn * 10)
            emit("answer_done")
            page.locator("#stopShare").click()
        print("Tab and window captures rejected click requests.", flush=True)

        share("monitor", "screen")
        remember = page.locator("#rememberInput")
        expect(remember).to_be_checked()
        remember.uncheck()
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
        assert receipt("marker_result", 42, True)["surface"] == "desktop"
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
        emit("answer_done")
        # A passive marker on a retained image should reach the desktop when
        # its target is unchanged, even after 4s, without granting a click.
        page.evaluate("syntheticDisplay.offset += 14000; syntheticDisplay.hold = true")
        begin(6)
        emit("show_click", id=60, frame_id=50, tool="show_click", x=800, y=750)
        page.wait_for_function("typeof syntheticDisplay.deliver === 'function'")
        assert not page.evaluate("syntheticDisplay.receipts.some(m => m.id === 60)")
        page.evaluate("syntheticDisplay.hold = false; syntheticDisplay.deliver('sent')")
        assert receipt("marker_result", 60, True)["surface"] == "desktop"
        assert page.evaluate("syntheticDisplay.marks") == [[800, 750], [800, 750]]
        click(61, 50)
        page.evaluate("syntheticDisplay.ack = 'helper_timeout'")
        emit("show_click", id=62, frame_id=50, tool="show_click", x=800, y=750)
        result = receipt("marker_result", 62, False)
        assert result["reason"] == "helper_timeout"
        assert page.evaluate("syntheticDisplay.marks.length") == 3
        page.evaluate("""async () => {
            const fixture = syntheticDisplay;
            const video = fixture.probe = document.createElement('video');
            video.muted = true;
            video.srcObject = new MediaStream([fixture.track]);
            await video.play();
            const ctx = fixture.canvas.getContext('2d');
            ctx.fillStyle = 'black';
            ctx.fillRect(900,470,250,140);
        }""")
        page.wait_for_function("""() => {
            const ctx = document.createElement('canvas').getContext('2d');
            ctx.drawImage(syntheticDisplay.probe, 1024, 540, 1, 1, 0, 0, 1, 1);
            return ctx.getImageData(0,0,1,1).data[2] < 10;
        }""")
        emit("show_click", id=63, frame_id=50, tool="show_click", x=800, y=750)
        result = receipt("marker_result", 63, False)
        assert result["reason"] == "target_changed"
        assert page.evaluate("syntheticDisplay.marks.length") == 3
        assert page.evaluate("syntheticDisplay.clicks") == [[800, 750]]
        assert page.evaluate("syntheticDisplay.receipts.filter(m => m.type==='frame').at(-1).id") == 50
        print("Unchanged follow-up waited for bridge acknowledgement. Timeout and changed pixels failed without a preview.", flush=True)
        emit("answer_done")
        mode = page.locator("#eachTurn")
        mode.check()
        expect(page.locator("#shareStatus")).to_contain_text("every turn")
        assert page.evaluate("syntheticDisplay.receipts.filter(m=>m.type==='share').at(-1).each_turn")

        def automatic(turn):
            emit("turn_capture", turn=turn)
            record = page.evaluate("syntheticDisplay.receipts.at(-1)")
            assert record["type"] == "turn_frame" and record["turn"] == turn and record["attached"]
            emit("transcript", turn=turn, source="speech", text="Click Save.")
            emit("trace", stage="chat", kind="attachment",
                 data={"status": "ok", "tag": record["tag"], "frame_id": turn})

        automatic(7)
        click(71, 7)  # A shared frame does not grant mouse control.
        arm.check()
        expect(status).to_contain_text("Clicks on")
        click(72, 7)  # Captured before arming.
        emit("answer_done")
        automatic(8)
        click(81, 8, True)
        click(82, 8)
        emit("answer_done")
        automatic(9)
        page.evaluate("""() => {
            const ctx = syntheticDisplay.canvas.getContext('2d');
            ctx.fillStyle = 'white';
            ctx.fillRect(900,470,250,140);
        }""")
        page.wait_for_function("""() => {
            const ctx = document.createElement('canvas').getContext('2d');
            ctx.drawImage(syntheticDisplay.probe, 1024, 540, 1, 1, 0, 0, 1, 1);
            return ctx.getImageData(0,0,1,1).data[2] > 245;
        }""")
        click(91, 9)  # Button moved or disappeared.
        emit("answer_done")
        automatic(10)
        mode.uncheck()
        expect(page.locator("#shareStatus")).to_contain_text("on request")
        click(101, 10)
        emit("turn_capture", turn=11)
        assert not page.evaluate("syntheticDisplay.receipts.at(-1).attached")
        mode.check()
        page.locator("#setting-view_window_enabled").evaluate("el=>el.click()")
        expect(mode).to_be_disabled()
        emit("turn_capture", turn=12)
        assert not page.evaluate("syntheticDisplay.receipts.at(-1).attached")
        page.locator("#stopShare").click()
        emit("turn_capture", turn=13)
        assert not page.evaluate("syntheticDisplay.receipts.at(-1).attached")
        assert page.evaluate("syntheticDisplay.clicks") == [[800, 750], [800, 750]]
        print("Automatic frames respected opt-in, single use, changed pixels, mode, Tools and sharing stop.")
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
