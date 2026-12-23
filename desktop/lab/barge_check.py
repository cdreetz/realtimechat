"""Prime browser test. Speak through a fake microphone during actual playback."""
import os
import tempfile
import wave
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright

from check import sample
from points_check import BASE, event


def run(short=False):
    model = os.environ.get("RT_BENCH_MODEL", "gpt-6.2-sol")
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    question = sample("Stop." if short else "What is the capital of France?")
    speech = np.concatenate([np.zeros(12000), question, np.zeros(24000 * 45)])
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        path = Path(folder) / "question.wav"
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, 24000, 0, "NONE", ""))
            output.writeframes((np.clip(speech, -1, 1) * 32767).astype("<i2").tobytes())
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + str(path)])
        page = browser.new_page()
        if short:
            # Upgrade a saved preset from before interruption was enabled.
            # Keep its unrelated endpoint setting intact.
            page.add_init_script("""
                localStorage.setItem('realtime.voice.lab.v1.A', JSON.stringify({
                  barge:false, barge_ms:390, barge_threshold:0.86, endpoint_ms:460
                }));
            """)
        errors, events, words, reply = [], [], [], []
        levels = []
        page.on("pageerror", lambda _: errors.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        page.wait_for_selector("#connection.ready", timeout=20000)
        page.locator("#chatModel").select_option(value=model)
        expect(page.locator("#models")).to_contain_text(model)
        expect(page.locator("#barge")).to_be_checked()
        if short:
            expect(page.locator("#endpoint")).to_have_value("460")
        expect(page.locator("#setting-barge_ms")).to_have_value("180")
        expect(page.locator("#setting-barge_threshold")).to_have_value("0.65")
        expect(page.locator("#sync")).to_have_text("Applied")

        def receive(raw):
            msg = event(raw)
            kind = msg.get("type")
            if kind == "level" and "playback_on" in events and "muted" not in events:
                levels.append(msg["prob"])
            if kind == "silence":
                events.append("muted")
            if kind == "error":
                errors.append("gateway")
            if kind == "transcript" and msg.get("source") == "speech":
                words.append(msg["text"].lower())
                events.append("transcribed")
            if kind == "delta" and words:
                reply.append(msg["text"])
            if kind == "timing" and msg["turn"] == 2 and msg["event"] == "first_audio":
                events.append("reply_audio")

        def sent(raw):
            msg = event(raw)
            if msg.get("type") in ("mic", "playback"):
                events.append(msg["type"] + ("_on" if msg["active"] else "_off"))

        ws.on("framereceived", receive)
        ws.on("framesent", sent)
        page.locator("#sampleText").fill(
            "I am going to read a story about a train that leaves a quiet station in the morning. "
            "It passes through a forest and crosses a long bridge over the river.")
        page.locator("#sample").click()
        expect(page.locator("#playing")).to_be_visible(timeout=15000)
        if short:
            with ws.expect_event("framereceived", predicate=lambda raw:
                                 event(raw).get("type") == "silence", timeout=5000):
                page.locator("#mic").click()
            expect(page.locator("#playing")).to_be_hidden()
            expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
            assert not errors and max(levels, default=0) >= .65
            assert events[:4] == ["playback_on", "mic_on", "muted", "playback_off"], events
            page.locator("#stop").click()
            browser.close()
            print("Saved preset upgraded. A one-word interruption muted playback after",
                  len(levels), "VAD frames with the mic still active.")
            return
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") == "answer_done" and event(raw).get("turn") == 2,
                             timeout=30000):
            page.locator("#mic").click()
        print(model, "Playback and microphone events", events, "ASR", words)
        expected = ["playback_on", "mic_on", "muted", "playback_off", "transcribed", "reply_audio"]
        assert [events.index(e) for e in expected] == sorted(events.index(e) for e in expected)
        assert "mic_off" not in events and events.count("mic_on") == 1
        assert max(levels, default=0) >= .65
        assert len(words) == 1 and "france" in words[0] and "paris" in "".join(reply).lower()
        assert not errors
        expect(page.locator("#mic")).to_have_attribute("aria-pressed", "true")
        page.locator("#stop").click()
        browser.close()
        print("Speech during playback stopped the sample and produced a new spoken answer.")


if __name__ == "__main__":
    run(short=True)
    run()
