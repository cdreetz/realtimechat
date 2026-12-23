"""Prime-only browser check. Real lab and models, synthetic pixels and no devices."""
import base64
import io
import json
import os
import re
import tempfile
import wave
from pathlib import Path

from PIL import Image
from playwright.sync_api import expect, sync_playwright
from check import sample

BASE = "http://127.0.0.1:" + str(int(os.getenv("RT_LAB_PORT", "8123")))
# The two controls change rows in the uploaded fixture, so reusing an old
# display frame or interpreting display pixels as normalized points fails.
DISPLAY = """
const fixture = window.syntheticDisplay = {calls: 0};
function draw(scale) {
  const canvas = document.createElement('canvas');
  canvas.width = 1280 * scale;
  canvas.height = 720 * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  ctx.fillStyle = '#f5f6fa';
  ctx.fillRect(0, 0, 1280, 720);
  ctx.fillStyle = '#169e35';
  ctx.beginPath();
  ctx.arc(640, 360, 110, 0, 2*Math.PI);
  ctx.fill();
  ctx.font = 'bold 48px sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  function button(x, y, name, color) {
    ctx.fillStyle = color;
    ctx.fillRect(x-160, y-65, 320, 130);
    ctx.fillStyle = 'white';
    ctx.fillText(name, x, y);
  }
  button(1024, scale === 1 ? 540 : 180, 'Save', '#1550c4');
  button(256, scale === 1 ? 180 : 540, 'Cancel', '#bd253b');
  return canvas;
}
fixture.wide = () => draw(2).toDataURL('image/png').split(',')[1];
navigator.mediaDevices.getDisplayMedia = async options => {
  fixture.calls++;
  fixture.withAudio = !!options?.audio;
  const canvas = draw(1);
  const stream = canvas.captureStream(10);
  fixture.track = stream.getVideoTracks()[0];
  const settings = fixture.track.getSettings.bind(fixture.track);
  fixture.track.getSettings = () => ({...settings(), displaySurface: 'window'});
  // A static canvas can otherwise stop presenting before video.play().
  const timer = setInterval(() => {
    if (fixture.track.readyState === 'ended') { clearInterval(timer); return; }
    canvas.getContext('2d').fillRect(0, 0, 1, 1);
  }, 110);
  return stream;
};
"""


def event(raw):
    return json.loads(raw) if isinstance(raw, str) else {}


def select_model(page, model):
    # The single-provider picker is disabled when its model is already selected.
    picker = page.locator("#chatModel")
    if picker.input_value() != model:
        expect(picker).to_be_enabled()
        picker.select_option(value=model)
    expect(page.locator("#models")).to_contain_text(model)


def run():
    monitor = os.getenv("RT_TEST_MONITOR") == "1"
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    frames, requests, points, shares, errors = [], [], [], [], []
    marker_results = []

    def sent(raw):
        message = event(raw)
        if message.get("type") == "share":
            shares.append((message["active"], message.get("each_turn", False)))
        if message.get("type") == "marker_result":
            marker_results.append(message)
        data = message.get("image")
        if data:
            with Image.open(io.BytesIO(base64.b64decode(data, validate=True))) as img:
                frames.append((message["type"], message.get("id"), img.size, img.format, len(data)))

    def received(raw):
        message = event(raw)
        kind = message.get("type")
        if kind == "view_window":
            requests.append(message["id"])
        elif kind == "show_click":
            points.append((message["id"], message["x"], message["y"], message.get("label", "")))
        elif kind == "error":
            errors.append("server")

    def observe(ws):
        ws.on("framesent", sent)
        ws.on("framereceived", received)

    with tempfile.TemporaryDirectory() as temp, sync_playwright() as pw:
        args = []
        if monitor:
            # Run through the complete mic path with synthetic speech and a synthetic screen.
            import numpy as np
            spoken = sample("Point to the Save button on my screen.")
            fixture = Path(temp) / "question.wav"
            with wave.open(str(fixture), "wb") as wav:
                wav.setparams((1, 2, 24000, 0, "NONE", ""))
                sound = np.concatenate([np.zeros(12000), spoken, np.zeros(24000 * 20)])
                wav.writeframes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
            args = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                    "--use-file-for-fake-audio-capture=" + str(fixture)]
        browser = pw.chromium.launch(args=args)
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width":1280,"height":720})
        marks = []
        def marker(route):
            line = route.request.post_data.split()
            assert line[0] == "a"*64
            command = line[2:]
            if command[:1] == ["screen"]:
                assert command[1] == "1280x720"
                command = command[2:]
                if command[:1] == ["point"]:
                    command = command[1:]
            marks.append(" ".join(command))
            route.fulfill(status=204,headers={"Access-Control-Allow-Origin": BASE})
        page.route("http://127.0.0.1:49991/mark", marker)
        page.add_init_script(DISPLAY.replace("'window'", "'monitor'") if monitor else DISPLAY)
        page.on("pageerror", lambda _: errors.append("browser"))
        page.on("websocket", observe)
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token + ".49991." + "a"*64)
        ws = opened.value
        page.wait_for_selector("#connection.ready", timeout=20000)
        assert page.url == BASE + "/"
        def calls():
            return page.evaluate("syntheticDisplay.calls")

        assert calls() == 0 and not frames and not shares
        expect(page.locator("#eachTurn")).to_be_checked()
        page.locator("#eachTurn").uncheck()
        page.locator("#share").click()
        surface = "screen" if monitor else "window"
        expect(page.locator("#shareStatus")).to_contain_text(f"Sharing {surface} on request")
        assert shares == [(True, False)] and calls() == 1 and not frames
        assert not page.evaluate("syntheticDisplay.withAudio")

        def ask(text):
            page.locator("#question").fill(text)
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=45000):
                page.locator("#send").click()
            assert not errors

        def check_point(name, center_x, reason=None):
            identifier, x, y, label = points[-1]
            assert 0 <= x <= 1000 and 0 <= y <= 1000
            assert name.lower() in label.lower()
            assert abs(x - center_x) <= 125 and abs(y - 750) <= 91
            assert len(marker_results) == len(points)
            result = marker_results[-1]
            assert result["id"] == identifier and "image" not in result
            expect(page.locator(".point-preview, .point-ring, .receipt[data-tool=show_click] img")).to_have_count(0)
            if reason:
                assert result["ok"] is False and result["reason"] == reason and "surface" not in result
            else:
                assert result["ok"] is True and result["surface"] == "desktop"
                assert marks == [f"{x} {y}"]
            print(f"{name} at ({x}, {y}) returned {reason or 'desktop'}", flush=True)

        ask("What is two plus two? Give just the number.")
        assert not frames and not requests and not points
        print("Sharing starts on request. Ordinary question sent no frame.", flush=True)
        if monitor:
            page.wait_for_selector("#playing", state="hidden")
            with ws.expect_event("framereceived", predicate=lambda raw: event(raw).get("type")
                                 in ("answer_done", "error"), timeout=20000):
                page.locator("#mic").click()
            assert not errors
            expect(page.locator(".user span").last).to_contain_text(re.compile(r"save", re.I))
            page.locator("#mic").click()
            print("Simulated spoken question transcribed and answered.", flush=True)
        else:
            ask("Point to the Save button on my screen.")
        assert len(frames) == len(requests) == len(points) == 1
        assert frames[0][:3] == ("frame", requests[0], (1280, 720))
        check_point("Save", 800, None if monitor else "monitor_required")
        if monitor:
            page.screenshot(path="/tmp/lab-synthetic-monitor.png")
            print("Full-screen fixture triggered one normalized overlay request.",flush=True)
        else:
            assert not marks
        ask("What color is the circle on my screen? Say just the color.")
        assert len(frames) == len(requests) == 2 and len(points) == 1
        assert requests[0] != requests[1] and frames[1][:2] == ("frame", requests[1])
        expect(page.locator("#chat .assistant span").last).to_contain_text(re.compile(r"\bgreen\b", re.I))
        page.locator("#stopShare").click()
        page.wait_for_function("syntheticDisplay.track.readyState === 'ended'")
        ask("Point to the Save button on my screen.")
        assert calls() == 1 and len(frames) == len(requests) == 2 and len(points) == 1
        assert [active for active, _ in shares] == [True, False]
        print("View-only answer verified. Revocation stopped capture and stale pointing.", flush=True)

        wide = base64.b64decode(page.evaluate("syntheticDisplay.wide()"))
        assert Image.open(io.BytesIO(wide)).width == 2560
        page.locator("#file").set_input_files({"name": "wide.png", "mimeType": "image/png", "buffer": wide})
        expect(page.locator("#use")).to_be_visible()
        assert len(frames) == 2
        page.locator("#use").click()
        expect(page.locator("#imageLabel")).to_contain_text("next question")
        assert len(frames) == 3 and frames[2][0] == "image" and frames[2][2] == (1536, 864)
        assert all(fmt == "JPEG" and size <= 491520 for _, _, _, fmt, size in frames)
        ask("Point to the Cancel button in the image.")
        expect(page.locator("#imageReview")).to_be_hidden()
        assert len(points) == 2 and len(frames) == 3 and calls() == 1
        check_point("Cancel", 200, "image_only")
        ask("Point to the Save button on my screen.")
        assert len(points) == len(requests) == 2 and len(frames) == 3 and calls() == 1
        expect(page.locator(".point-preview")).to_have_count(0)
        assert (len(marks) == 2 and marks[-1] == "hide") if monitor else not marks
        print("Reviewed 2560px upload sent once at 1536px. No JS or server errors.")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        # Playwright exception strings can include private links or payloads.
        import traceback
        line = [f.lineno for f in traceback.extract_tb(error.__traceback__) if f.filename.endswith("points_check.py")]
        print("Point check failed", type(error).__name__, "at", line)
        raise SystemExit(1)
