// Browser fault injection for the actual shipped UI. Supply ordered events
// at the WebSocket boundary. All playback and capture use real Chromium nodes.
const assert = require("node:assert/strict");

module.exports = async function testSpeech(browser, url) {
  const page = await browser.newPage();
  page.setDefaultTimeout(7000);
  const errors = [], decisions = [], voiceSettings = [];
  page.on("pageerror", e => errors.push(e.message));
  await page.addInitScript(() => {
    // Measure the graph immediately upstream of the device. A UI label or a
    // stopped source counter alone cannot prove that scheduled sound stopped.
    window.meters = [];
    const connect = AudioNode.prototype.connect;
    AudioNode.prototype.connect = function(target, ...args) {
      if (this instanceof GainNode && target instanceof AudioDestinationNode) {
        const meter = this.context.createAnalyser();
        meter.fftSize = 512;
        window.meters.push(meter);
        connect.call(this, meter);
        connect.call(meter, target);
        return target;
      }
      return connect.call(this, target, ...args);
    };
    window.signal = () => window.meters.some(meter => {
      if (meter.context.state !== "running") return false;
      const values = new Float32Array(meter.fftSize);
      meter.getFloatTimeDomainData(values);
      return values.some(sample => Math.abs(sample) > 0.02);
    });
  });

  let wire, firstPacket;
  const microphoneStarted = new Promise(resolve => { firstPacket = resolve; });
  const send = obj => wire.send(JSON.stringify(obj));
  const state = state => send({ type: "state", state });
  const transcript = (text, final) => send({ type: "transcript", text, final });
  const reset = () => send({ type: "clear_audio" });
  const approval = (id, ms = 0) => send({ type: "action", id, ms, status: "approval",
    action: { kind: "activate_control", app: "calculator" }, detail: "Press the Divide button" });
  await page.routeWebSocket("**/ws", route => {
    wire = route;
    const settings = [];
    voiceSettings.push(settings);
    route.onMessage(raw => {
      if (typeof raw !== "string") { firstPacket(raw.length); return; }
      const m = JSON.parse(raw);
      if (m.type === "auth") send({ type: "ready", live: false, platform: "linux", model: "fixture",
        tasks: true, agent: true, voice: true, local_asr: true, tts: true });
      if (m.type === "approve") decisions.push(m);
      if (m.type === "tts") settings.push(m.enabled);
      if (m.type === "mic") send(m);
      if (m.type === "stop") send({ type: "mic", enabled: false });
      if (m.type === "text") {
        if (m.text === "Pending first") return;
        if (m.text === "Pending second") {
          reset();
          state("hearing");
          transcript("Pending first", true);
          approval(91);
          wire.send(tone);
        }
        reset();
        state("hearing");
        transcript(m.text, m.final);
        if (m.final) state("thinking");
      }
    });
  });

  const tone = Buffer.alloc(48000);
  for (let i = 0; i < 24000; i++) tone.writeInt16LE(Math.round(12000 * Math.sin(2 * Math.PI * 440 * i / 24000)), 2 * i);
  async function begin(name) {
    await page.locator("#text").fill(name);
    await page.locator("#text").press("Enter");
    await page.locator("#messages .user:not(.partial) p").filter({ hasText: name }).waitFor();
  }
  async function speak() {
    wire.send(tone);
    wire.send(tone);
    await page.waitForFunction(() => window.signal());
  }
  async function expectSilence() {
    // A two-second tone must not be able to run out naturally and pass.
    await page.waitForFunction(() => !window.signal(), null, { timeout: 400 });
    // Check subsequent audio quanta as well, in case a queued source resumes.
    assert.equal(await page.evaluate(async () => {
      const until = performance.now() + 140;
      while (performance.now() < until) {
        await new Promise(requestAnimationFrame);
        if (window.signal()) return false;
      }
      return true;
    }), true);
  }

  try {
    await page.goto(url);
    await page.locator("#connection.online").waitFor();
    assert.match(await page.locator("#hint").textContent(), /locally/);
    send({ type: "tasks", items: [] });
    send({ type: "tasks", items: [{ id: 7, status: "done", objective: "Draft", output: "Ready" }] });
    await page.locator("#worker-result").filter({ hasText: "result ready" }).click();
    await page.locator("#close-tasks").click();
    await begin("First turn");
    await speak();
    const activity = () => page.locator("#connection").evaluate(el => JSON.parse(el.dataset.activity));
    assert.deepEqual(await activity(), ["off", "0", "1", "0", "1", "0", "0"]);
    await page.locator("#stop").click();
    // These frames are already in transit when the browser sends Stop.
    transcript("obsolete turn", true);
    wire.send(tone);
    approval(1);
    await expectSilence();
    assert.deepEqual(await activity(), ["off", "0", "0", "0", "0", "0", "0"]);
    assert.equal(await page.locator("#approval").isVisible(), false);
    assert.equal(await page.locator("#messages").getByText("obsolete turn").count(), 0);

    await page.locator("#text").fill("Pending first");
    await page.locator("#text").press("Enter");
    await begin("Pending second");
    assert.equal(await page.locator("#messages").getByText("Pending first").count(), 0);
    await expectSilence();
    await begin("Review target");
    approval(2, 43500);
    await page.locator("#approval").getByText("Press the Divide button").waitFor();
    await page.evaluate(() => { window.expired = document.querySelector("#approval button:last-child"); });
    await page.locator("#approval").waitFor({ state: "hidden" });
    approval(3);
    await page.locator("#approval").waitFor();
    await page.evaluate(() => window.expired.click());
    await page.getByRole("button", { name: "Decline" }).click();
    await begin("After expiry");
    assert.deepEqual(decisions, [{ type: "approve", id: 3, allow: false }]);
    await speak();
    await page.locator("#mic").click();
    await page.locator('#mic[aria-pressed="true"] span').filter({ hasText: "Mute mic" }).waitFor();
    assert.equal(await Promise.race([microphoneStarted, new Promise((_, reject) => {
      setTimeout(() => reject(Error("Mic sent no frames")), 5000).unref();
    })]), 960);
    reset();
    state("hearing");
    transcript("Open Notes and", false);
    send({ type: "preview", actions: [{ kind: "open_app", app: "notes" }, { kind: "open_app", app: "editor" }] });
    await expectSilence();
    assert.match(await page.locator("#tentative p").textContent(), /Notes.*Editor/);
    transcript("Open Calculator", true);
    await page.locator("#tentative").waitFor({ state: "hidden" });
    await page.locator("#stop").click();

    await begin("Oversized voice");
    wire.send(tone);
    wire.send(Buffer.alloc(31 * 48000));
    await page.locator("#notice").filter({ hasText: "queue full" }).waitFor();
    await expectSilence();
    await begin("Disconnect now");
    await speak();
    approval(4);
    await page.locator("#approval").waitFor();
    await wire.close();
    await page.locator("#reconnect").waitFor();
    await page.waitForFunction(() => window.meters.every(m => m.context.state === "closed"));
    assert.equal(await page.locator("#approval").isVisible(), false);
    assert.equal(await page.locator("#stream").isChecked(), false);

    // The next transcript proves the fixture processed the preceding settings.
    // Even a transient enable could send a private answer to cloud speech.
    await page.locator("#reconnect").click();
    await page.locator('#speaker[aria-pressed="true"]').waitFor();
    await page.locator("#speaker").click();
    await begin("Muted before disconnect");
    assert.deepEqual(voiceSettings.at(-1), [true, false]);
    await wire.close();
    await page.locator("#reconnect").click();
    await page.locator("#connection.online").waitFor();
    await begin("Muted after reconnect");
    assert.deepEqual(voiceSettings.at(-1), [false]);
    assert.equal(await page.locator("#speaker").getAttribute("aria-pressed"), "false");

    // A reload creates a new page and should still use the previous default.
    await page.reload();
    await page.locator("#connection.online").waitFor();
    await begin("Fresh page");
    assert.deepEqual(voiceSettings.at(-1), [true]);
    assert.equal(await page.locator("#speaker").getAttribute("aria-pressed"), "true");
    assert.deepEqual(errors, []);
    console.log("Chromium Web Audio interruption, reconnect mute, fresh voice default, stale approval and partial revision checks passed.");
  } finally {
    await page.close();
  }
};
