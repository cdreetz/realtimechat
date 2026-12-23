"""Prime-only check of actual browser playback during streamed generation."""
import os
from pathlib import Path

import numpy as np
from playwright.sync_api import expect, sync_playwright

from points_check import BASE, event, select_model
from trace_check import number
from qwen_contract import V3


MODEL = os.environ.get("RT_BENCH_MODEL", "gpt-6.2-sol")
PROMPT = """Repeat this text exactly. No introduction or commentary.

The train is here. The doors slide open and a conductor steps onto the platform.
We find our seats beside a wide window and put our bags away.
The train pulls out slowly, passing rows of houses and small gardens.
Beyond the town, the tracks curve along the edge of the river.
Several ducks swim toward the reeds as a fishing boat passes by.
We take out our sandwiches and watch the clouds above the hills.
At the next station, a family boards with a large blue suitcase.
The youngest child waves to a friend on the other side of the glass.
Soon the train is racing through fields again, heading toward the coast."""

# The native engine can finish the short passage before Kokoro has synthesized
# the first sentence. Keep the playback overlap assertion, using a longer text.
if V3:
    PROMPT += """
There is a line of bright white sailboats along the horizon.
We cross a bridge just as a small boat passes underneath.
I see a lighthouse at the end of a rocky path on the shore.
The path winds around a little bay with a pebble beach.
Some people are standing on the rocks with fishing rods.
A group of children carry a red kite down to the water.
They wait for the wind to pick up and send it into the sky.
The train enters a tunnel and the windows turn dark.
On the other side we see the roofs of the harbor town.
The conductor comes by again to collect our tickets.
The family across the aisle is ready to leave the train.
We look at the map and find the name of our stop.
The sun is low over the sea when we finally arrive.
We pick up our bags and step out into the fresh air.
Our friends are waiting on the platform by the clock."""

# Observe the real Web Audio clock before the model's last token and at
# model_complete. This leaves scheduling, playback, and the server unmodified.
OBSERVE = """
window.proof = {buffers: 0, beforeLastDelta: false, beforeComplete: false};
const start = AudioBufferSourceNode.prototype.start;
let first, initial;
AudioBufferSourceNode.prototype.start = function(...args) {
  const result = start.apply(this, args);
  if (this.buffer?.length) {
    proof.buffers++;
    if (!initial) initial = {at: args[0] || this.context.currentTime, when: performance.now()};
    if (!first && this.buffer.getChannelData(0).some(value => Math.abs(value) > 0.001)) {
      first = {context: this.context, at: args[0] || this.context.currentTime};
      proof.leadingQuietMs = Math.round((first.at - initial.at) * 1000);
      proof.quietDeliveryMs = Math.round(performance.now() - initial.when);
    }
  }
  return result;
};
window.WebSocket = class extends WebSocket {
  constructor(...args) {
    super(...args);
    this.addEventListener('message', e => {
      if (typeof e.data !== 'string' || !first || first.context.state !== 'running') return;
      const msg = JSON.parse(e.data);
      const elapsed = (first.context.currentTime - first.at) * 1000;
      if (elapsed > 0 && msg.type === 'delta' && msg.text) proof.beforeLastDelta = true;
      if (msg.type === 'timing' && msg.event === 'model_complete') {
        proof.beforeComplete = elapsed > 0;
        proof.leadMs = Math.round(elapsed);
      }
    });
  }
};
"""


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    order, timings, failures = [], [], []

    def receive(raw):
        if isinstance(raw, bytes):
            pcm = np.frombuffer(raw, dtype="<f4")
            if pcm.size and np.max(np.abs(pcm)) > 0.001:
                order.append("pcm")
            return
        msg = event(raw)
        if msg.get("type") == "timing":
            timings.append(msg)
            order.append(msg["event"])
        elif msg.get("type") == "delta" and msg.get("text"):
            order.append("text")
        elif msg.get("type") == "error":
            failures.append("gateway")

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page()
        page.on("pageerror", lambda _: failures.append("browser"))
        page.add_init_script(OBSERVE)
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token)
        ws = opened.value
        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page, MODEL)
        number(page, "max_completion_tokens", 512)
        expect(page.locator("#sync")).to_have_text("Applied")
        page.locator("#question").fill(PROMPT)
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") in ("answer_done", "error"), timeout=60000):
            page.locator("#send").click()
        proof = page.evaluate("proof")
        page.locator("#stop").click()
        browser.close()
    print(MODEL, "Web Audio", proof)
    ms = {}
    for msg in timings:
        ms.setdefault(msg["event"], msg["ms"])
    print("Server ms", ms, "sentence events", order.count("sentence_ready"))
    assert not failures and order.count("model_request") == 1
    sentences = [msg for msg in timings if msg["event"] == "sentence_ready"]
    assert len(sentences) >= 2 and order.count("first_audio") == 1
    assert [msg["sentence"] for msg in sentences] == list(range(1, len(sentences) + 1))
    assert sentences[0]["reason"] == "punctuation"
    assert proof["buffers"] >= len(sentences) and "audio_complete" in ms
    assert ms["sentence_ready"] <= ms["first_audio"] < ms["model_complete"]
    assert order.index("first_audio") < order.index("pcm") < order.index("model_complete")
    assert "text" in order[order.index("pcm") + 1:order.index("model_complete")]
    assert proof["beforeLastDelta"] and proof["beforeComplete"]
    print("Web Audio started before the final text delta and model completion.")


if __name__ == "__main__":
    try:
        run()
    except Exception as error:
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(error.__traceback__)
                 if f.filename.endswith("sentence_check.py")]
        print("Sentence check failed", type(error).__name__, "at", lines)
        raise SystemExit(1)
