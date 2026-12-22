"""Run inside the lab sandbox. Uses synthetic frames, no laptop devices."""
import io
import os
import re
import json
from pathlib import Path
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw
from playwright.sync_api import sync_playwright, expect
from websockets.sync.client import connect

base = "http://127.0.0.1:" + str(int(os.getenv("RT_LAB_PORT", "8123")))
token = (Path.home() / ".rt-lab-token").read_text().strip()


def sample(text="Could you tell me what two plus two is?"):
    chunks = []
    with connect(base.replace("http:", "ws:") + "/ws", origin=base,
                 subprotocols=["lab", token]) as ws:
        ready = json.loads(ws.recv(timeout=20))
        assert ready["type"] == "ready"
        print("Runtime settings", len(ready["tuning"]))
        ws.send(json.dumps({"type": "sample", "text": text}))
        while True:
            out = ws.recv(timeout=12)
            if isinstance(out, bytes):
                chunks.append(np.frombuffer(out, dtype="<f4"))
            else:
                event = json.loads(out)
                assert event["type"] != "error"
                if event["type"] == "answer_done":
                    break
    return np.concatenate(chunks)


def run():
    pcm = sample()
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "fixture.wav"
        # Three seconds of room noise, one spoken question and a long tail.
        room = np.random.default_rng(7).normal(0, 0.003, 24000 * 3)
        data = np.concatenate([room, pcm, np.zeros(24000 * 18)])
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", ""))
            output.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + str(path)])
        page = browser.new_page(viewport={"width": 1180, "height": 850})
        errors = []
        page.on("pageerror", lambda _: errors.append(True))
        page.goto(base + "/#" + token)
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        assert page.url == base + "/"
        page.locator("#slotB").click()
        page.locator("#onset").fill("300")
        expect(page.locator("#sync")).to_have_text("Applied")
        assert page.locator("#onset").input_value() == "300"
        assert page.locator("#threshold").input_value() == "0.45"
        with page.expect_navigation():
            page.locator("#update").click()
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        assert page.url == base + "/"
        assert page.locator("#onset").input_value() == "300"
        assert page.locator("#slotB").get_attribute("aria-pressed") == "true"
        assert page.locator("#mic").get_attribute("aria-pressed") == "false"
        print("Browser refreshed in place with unsaved tuning and mic off")
        page.locator("#slotA").click()
        expect(page.locator("#sync")).to_have_text("Applied")
        assert page.locator("#onset").input_value() == "160"
        print("A/B speech onset 160 → 300 → 160 confirmed")
        page.locator("#mic").click()
        page.wait_for_selector('#mic[aria-pressed="true"]')
        page.wait_for_timeout(2100)
        assert "REALTIME" not in page.locator("#chat").inner_text()
        print("No reply to synthetic room noise")
        page.wait_for_selector("#playing:visible", timeout=12000)
        text = page.locator("#chat").inner_text()
        print("Mic exchange", text)
        assert "four" in text.lower() or "4" in text
        page.locator("#stop").click()
        assert page.locator("#mic").get_attribute("aria-pressed") == "false"
        image = Image.new("RGB", (480, 240), "white")
        ImageDraw.Draw(image).rectangle((90, 20, 390, 220), fill="red")
        buf = io.BytesIO()
        image.save(buf, "PNG")
        page.locator("#file").set_input_files({"name": "card.png", "mimeType": "image/png",
                                               "buffer": buf.getvalue()})
        page.locator("#use").click()
        expect(page.locator("#imageLabel")).to_contain_text("next question")
        page.locator("#question").fill("What color is the rectangle in the image? Say just the color.")
        page.locator("#send").click()
        expect(page.locator("#chat")).to_contain_text(
            re.compile(r"\bred\b", re.I), timeout=12000, use_inner_text=True)
        assert page.locator("#imageReview").is_hidden()
        assert not errors
        print("Image reviewed, sent once, identified as red. No JS errors.")
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        print("Lab check failed", type(error).__name__, str(error).replace(token, "[redacted]")[:650])
        raise SystemExit(1)
