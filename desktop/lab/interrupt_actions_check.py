"""Prime. Interrupt an eight-second tool with generated speech and verify the exact next request."""
import os
import re
from pathlib import Path
import tempfile
import traceback
import wave

import numpy as np
from playwright.sync_api import expect, sync_playwright

from check import sample
from controls_check import BASE, CONTROLS
from points_check import event, select_model


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    voice = sample("Press Escape.")
    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "interrupt.wav"
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", ""))
            data = np.concatenate([np.zeros(12000), voice, np.zeros(24000 * 40)])
            audio.writeframes((np.clip(data, -1, 1) * 32767).astype("<i2").tobytes())
        browser = pw.chromium.launch(args=["--use-fake-ui-for-media-stream",
            "--use-fake-device-for-media-stream", "--use-file-for-fake-audio-capture=" + str(path)])
        page = browser.new_page(viewport={"width":1280,"height":900},screen={"width":1280,"height":720})
        page.add_init_script(CONTROLS)
        ticks, cut, transcripts, requests, errors = {}, [], [], [], []
        page.on("pageerror", lambda _: errors.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        ws = opened.value

        def received(raw):
            e = event(raw)
            if e.get("type") == "error":
                errors.append("gateway")
            if e.get("type") == "superseded":
                cut.append(e)
            if e.get("type") == "transcript":
                transcripts.append(e["text"])
                print("Transcript",e["text"][:150],flush=True)
            if e.get("type") == "trace" and e.get("kind") == "request":
                requests.append(e["data"])
            if e.get("type") == "timing" and e.get("turn") == 2:
                ticks.setdefault(e["event"],e["ms"])

        ws.on("framereceived",received)
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page,os.environ.get("RT_BENCH_MODEL","Qwen/Qwen4-35B-A3B"))
        page.locator("#share").click()
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()
        expect(page.locator("#setting-interrupt_actions")).to_be_checked()
        page.locator("#question").fill(
            "Use one action call to sleep for 8000 ms then press the down arrow once.")
        with ws.expect_event("framereceived",predicate=lambda raw:
                             event(raw).get("type") == "action",timeout=16000) as dispatch:
            page.locator("#send").click()
        actions = event(dispatch.value)["args"]["commands"]
        assert actions[0] == {"op":"sleep","ms":8000}, actions
        assert actions[1:] == [{"op":"press","key":"down"}], actions
        dispatched = page.evaluate("performance.now()")
        with ws.expect_event("framereceived",predicate=lambda raw:
                             event(raw).get("type") == "answer_done" and event(raw).get("turn") == 2,
                             timeout=25000):
            page.locator("#mic").click()
        print("Turn 2 timings",ticks,flush=True)
        posted = page.evaluate("syntheticDisplay.actions")
        print("Native operations",[(e["op"],e.get("key")) for e in posted])
        assert len(cut) == 1 and cut[0]["turn"] == 1 and cut[0]["by_turn"] == 2
        assert len(transcripts) == 2 and re.search(r"\besc(?:ape)?\b",transcripts[1],re.I)
        assert "queued" not in ticks and ticks["submitted"]-ticks["asr_final"] < 200
        assert ticks["tool_result"] < 5000
        assert not errors and len(posted) == 1 and posted[0] == {"op":"press","key":"escape"}
        history = requests[1]["messages"]
        assert history[-3]["tool_calls"][0]["id"] == history[-2]["tool_call_id"]
        assert "interrupted" in history[-2]["content"]
        assert history[-1]["content"][0]["text"] == transcripts[1]
        assert history[-1]["content"][1]["image_url"]["url"] == "[image:2]"
        expect(page.locator("#mic")).to_have_attribute("aria-pressed","true")
        expect(page.locator("#allowControls")).to_be_checked()
        expect(page.locator("#chat")).to_contain_text("stopped for your next instruction")
        # Keep the session armed past the original timer's deadline. Calling
        # Stop earlier could mask a leaked batch that would send Down later.
        page.wait_for_function("start => performance.now() > start + 8300", arg=dispatched, timeout=10000)
        assert page.evaluate("syntheticDisplay.actions") == posted and not errors
        print("Original deadline passed. No late input.", flush=True)
        page.locator("#stop").click()
        browser.close()


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print("Failure", type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                                              if f.filename == __file__])
        raise SystemExit(1)
