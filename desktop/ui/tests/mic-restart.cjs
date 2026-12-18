// Run on the disposable Chromium host with playwright-core. The real app,
// worklet and fake device run in a browser. Only the transport is simulated.
const assert = require("node:assert/strict");
const { once } = require("node:events");
const { readFileSync } = require("node:fs");
const { createServer } = require("node:http");
const { resolve } = require("node:path");
const { chromium } = require("playwright-core");

async function test() {
  const executablePath = process.env.CHROMIUM_PATH || "/usr/bin/chromium";
  const browser = await chromium.launch({
    executablePath,
    args: ["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
  });
  // Worklet scripts can bypass page.route. Serve the five real assets on
  // loopback so the audio thread can load its module normally.
  const assets = new Map([["index.html", "text/html"], ["style.css", "text/css"],
    ["app.js", "text/javascript"], ["audio.js", "text/javascript"], ["mic.js", "text/javascript"]]);
  const server = createServer((req, res) => {
    const file = req.url.slice(1) || "index.html";
    if (!assets.has(file)) return res.writeHead(404).end();
    res.writeHead(200, { "Content-Type": assets.get(file) + "; charset=utf-8" });
    res.end(readFileSync(resolve(__dirname, "..", file)));
  });
  try {
    server.listen(0, "127.0.0.1");
    await once(server, "listening");
    const page = await browser.newPage();
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.addInitScript(() => {
      window.tracks = [];
      window.sourceStarts = 0;
      const capture = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
      navigator.mediaDevices.getUserMedia = async options => {
        const stream = await capture(options);
        window.tracks.push(...stream.getAudioTracks());
        if (window.delayPermission) {
          window.delayPermission = false;
          await new Promise(resolve => { window.grantPermission = resolve; });
        }
        return stream;
      };
      const start = AudioBufferSourceNode.prototype.start;
      AudioBufferSourceNode.prototype.start = function(...args) {
        ++window.sourceStarts;
        return start.apply(this, args);
      };
      const stop = AudioBufferSourceNode.prototype.stop;
      AudioBufferSourceNode.prototype.stop = function(...args) {
        if (this.buffer.duration > 1) window.longSourceStopped = true;
        return stop.apply(this, args);
      };
    });

    let wire, acknowledgeStop;
    const commands = [];
    const send = message => wire.send(JSON.stringify(message));
    const ack = enabled => send({ type: "mic", enabled });
    async function nativeStop(id) {
      const response = new Promise(resolve => { acknowledgeStop = resolve; });
      send({ type: "native_stop", id });
      const reply = await Promise.race([response, new Promise((_, reject) => {
        setTimeout(() => reject(Error("Missing native stop acknowledgement")), 4000).unref();
      })]);
      acknowledgeStop = null;
      assert.deepEqual(reply, { type: "ack_stop", id });
    }
    function stopped() {
      ack(false);
      send({ type: "clear_audio" });
      send({ type: "state", state: "idle" });
    }
    function speak(text) {
      send({ type: "clear_audio" });
      send({ type: "state", state: "hearing" });
      send({ type: "transcript", text, final: true });
      wire.send(Buffer.alloc(960, 32));
    }
    await page.routeWebSocket("**/ws", route => {
      wire = route;
      route.onMessage(raw => {
        if (typeof raw !== "string") return;
        const message = JSON.parse(raw);
        if (message.type === "auth") send({ type: "ready", live: false, voice: true, local_asr: true,
          tts: true, tasks: false, agent: false, model: "fixture", platform: "linux" });
        if (["mic", "stop", "ack_stop", "text", "approve"].includes(message.type)) commands.push(message);
        if (message.type === "ack_stop") acknowledgeStop?.(message);
      });
    });

    await page.goto("http://127.0.0.1:" + server.address().port + "/#token=synthetic");
    await page.locator("#connection.online").waitFor();
    const mic = page.locator("#mic");
    async function start() {
      await mic.click();
      try {
        await mic.locator("span").filter({ hasText: "Mic off" }).waitFor();
      } catch {
        throw Error(JSON.stringify({ commands, errors, notice: await page.locator("#notice span").textContent(),
          label: await mic.textContent(), tracks: await tracks() }));
      }
    }
    const tracks = () => page.evaluate(() => window.tracks.map(track => track.readyState));
    await start();
    await page.locator("#stop").click();
    await start();
    assert.deepEqual(await tracks(), ["ended", "live"]);
    // Both starts are still in flight. Release the old start, a spoken
    // command and the old Stop, then a fresh start, all in server order.
    ack(true);
    speak("Obsolete voice");
    ack(false);
    send({ type: "clear_audio" });
    send({ type: "state", state: "idle" });
    ack(true);
    send({ type: "metric", label: "Restart acknowledged", ms: 1 });
    await page.getByText("Restart acknowledged", { exact: true }).waitFor();
    assert.deepEqual(commands, [
      { type: "mic", enabled: true }, { type: "stop" }, { type: "mic", enabled: true }
    ]);
    assert.deepEqual(await tracks(), ["ended", "live"]);
    assert.equal(await page.evaluate(() => window.sourceStarts), 0);
    assert.equal(await page.getByText("Obsolete voice", { exact: true }).count(), 0);
    speak("Fresh voice");
    await page.getByText("Fresh voice", { exact: true }).waitFor();
    await page.waitForFunction(() => window.sourceStarts === 1);

    await mic.click();
    await start();
    // The old recognizer can restart at a speech boundary, then report a
    // failure before the server processes the explicit Mic off → Start pair.
    ack(true);
    speak("Superseded recognizer");
    ack(false);
    ack(false);
    ack(true);
    speak("Recovered voice");
    await page.getByText("Recovered voice", { exact: true }).waitFor();
    await page.waitForFunction(() => window.sourceStarts === 2);
    assert.equal(await page.getByText("Superseded recognizer", { exact: true }).count(), 0);
    assert.deepEqual(await tracks(), ["ended", "ended", "live"]);

    // A current server failure must still release the physical input.
    ack(false);
    await page.waitForFunction(() => window.tracks.every(track => track.readyState === "ended"));
    await start();
    await wire.close();
    await page.locator("#reconnect").waitFor();
    assert.deepEqual(await tracks(), Array(4).fill("ended"));
    await page.locator("#reconnect").click();
    await page.locator("#connection.online").waitFor();
    await start();
    ack(true);
    speak("Reconnected voice");
    await page.getByText("Reconnected voice", { exact: true }).waitFor();
    await page.locator("#stop").click();
    assert.deepEqual(await tracks(), Array(5).fill("ended"));
    stopped();

    // No local click on Stop. The native command must cancel an outstanding
    // permission call before acknowledging, even without an active track.
    await page.evaluate(() => { window.delayPermission = true; });
    await mic.click();
    await page.waitForFunction(() => !!window.grantPermission);
    const before = commands.length;
    await nativeStop(71);
    await page.evaluate(() => window.grantPermission());
    await page.waitForFunction(() => window.tracks.every(track => track.readyState === "ended"));
    assert.deepEqual(commands.slice(before), [{ type: "ack_stop", id: 71 }]);

    // Delay the server's mic:false until a genuinely fresh start is in
    // flight. The new microphone must remain usable.
    await start();
    stopped();
    ack(true);
    speak("After native stop");
    await page.getByText("After native stop", { exact: true }).waitFor();
    assert.equal((await tracks()).at(-1), "live");
    wire.send(Buffer.alloc(240000, 32));
    send({ type: "action", id: 34, status: "approval", ms: 0,
      action: { kind: "type_text", app: "editor", text: "Pending review" } });
    await page.locator("#approval").waitFor();
    const active = commands.length;
    await nativeStop(72);
    assert.deepEqual(commands.slice(active), [{ type: "ack_stop", id: 72 }]);
    assert.equal((await tracks()).at(-1), "ended");
    assert.equal(await page.locator("#approval").isVisible(), false);
    assert.equal(await page.evaluate(() => window.longSourceStopped), true);
    stopped();

    // Freeze only the test page's timers so even a zero-delay typing
    // callback remains pending until after the server-only stop arrives.
    await page.clock.install();
    await page.clock.pauseAt(new Date(Date.now() + 1000));
    await page.evaluate(() => {
      document.querySelector("#stream").click();
      const draft = document.querySelector("#text");
      draft.value = "Open Notes";
      draft.dispatchEvent(new Event("input"));
    });
    const typing = commands.length;
    await nativeStop(73);
    stopped();
    await page.clock.runFor(200);
    // A second acknowledgement fences any browser sends from the timer.
    await nativeStop(74);
    assert.deepEqual(commands.slice(typing), [
      { type: "ack_stop", id: 73 }, { type: "ack_stop", id: 74 }
    ]);
    assert.deepEqual(errors, []);
    console.log("Microphone restart, capture shutdown, reconnect and native Stop during permission, review, playback and typing passed.");
  } finally {
    await browser.close();
    server.closeAllConnections();
    server.close();
  }
}

test().catch(error => {
  console.error(error.message);
  process.exitCode = 1;
});
