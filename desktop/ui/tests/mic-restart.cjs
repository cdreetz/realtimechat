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
        window.preflight?.push("permission");
        if (window.delayDenial) {
          window.delayDenial = false;
          await new Promise(resolve => { window.denyPermission = resolve; });
          throw new DOMException("Synthetic denial", "NotAllowedError");
        }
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

    let wire, acknowledgeStop, heartbeatMode, micPrepare, remote = false, watchPCM = false;
    const commands = [], voices = [], pulses = [];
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
      const settings = [];
      const mode = heartbeatMode;
      let count = 0;
      voices.push(settings);
      route.onMessage(raw => {
        if (typeof raw !== "string") {
          if (watchPCM && raw.byteLength === 960) {
            watchPCM = false;
            route.send(JSON.stringify({ type: "metric", label: "PCM continued", ms: 1 }));
          }
          return;
        }
        const message = JSON.parse(raw);
        if (message.type === "auth") route.send(JSON.stringify({ type: "ready", live: false, voice: true,
          heartbeat: mode && true, remote, mic_prepare: micPrepare, local_asr: !remote, tts: true, tasks: true, agent: false,
          model: "fixture", platform: "linux" }));
        if (message.type === "heartbeat") {
          pulses.push(message.id);
          if (mode === "healthy") route.send(raw);
          if (mode === "stale") {
            // Duplicate from a previous session, wrong type, and unsent ID.
            for (const id of [pulses[0], String(message.id), message.id + 1000]) {
              route.send(JSON.stringify({ type: "heartbeat", id }));
            }
          }
          route.send(JSON.stringify({ type: "metric", label: mode + " pulse " + ++count, ms: 1 }));
        }
        if (message.type === "tts") settings.push(message.enabled);
        if (["mic", "mic_prepare", "mic_start", "mic_cancel", "stop", "ack_stop", "text", "approve", "task"]
          .includes(message.type)) commands.push(message);
        if (message.type === "ack_stop") acknowledgeStop?.(message);
      });
    });

    await page.goto("http://127.0.0.1:" + server.address().port + "/#token=synthetic");
    await page.locator("#connection.online").waitFor();
    const mic = page.locator("#mic");
    const activity = () => page.locator("#connection").evaluate(el => JSON.parse(el.dataset.activity));
    const quiet = micState => [micState, "0", "0", "0", "0", "0", "0"];
    assert.deepEqual(await activity(), quiet("off"));
    async function start() {
      await mic.click();
      try {
        await mic.locator("span").filter({ hasText: "Mute mic" }).waitFor();
      } catch {
        throw Error(JSON.stringify({ commands, errors, notice: await page.locator("#notice span").textContent(),
          label: await mic.textContent(), tracks: await tracks() }));
      }
    }
    const tracks = () => page.evaluate(() => window.tracks.map(track => track.readyState));
    await start();
    assert.deepEqual(await activity(), quiet("starting"), "Do not report listening before the helper acknowledges");
    await page.locator("#stop").click();
    assert.deepEqual(await activity(), quiet("off"));
    await start();
    assert.deepEqual(await tracks(), ["ended", "live"]);
    // Both starts are still in flight. Release the old start, a spoken
    // command and the old Stop, then a fresh start, all in server order.
    ack(true);
    speak("Obsolete voice");
    send({ type: "mic", enabled: false, reason: "spoken_stop", phrase: "stop" });
    send({ type: "clear_audio" });
    send({ type: "state", state: "idle" });
    ack(true);
    send({ type: "metric", label: "Restart acknowledged", ms: 1 });
    await page.getByText("Restart acknowledged", { exact: true }).waitFor();
    assert.deepEqual(await activity(), quiet("listening"));
    assert.deepEqual(commands, [
      { type: "mic", enabled: true }, { type: "stop" }, { type: "mic", enabled: true }
    ]);
    assert.deepEqual(await tracks(), ["ended", "live"]);
    assert.equal(await page.locator("#speech-link").textContent(), "");
    assert.equal(await page.evaluate(() => window.sourceStarts), 0);
    assert.equal(await page.getByText("Obsolete voice", { exact: true }).count(), 0);
    speak("Fresh voice");
    await page.getByText("Fresh voice", { exact: true }).waitFor();
    await page.waitForFunction(() => window.sourceStarts === 1);

    await mic.click();
    await start();
    // The old recognizer can restart at a speech boundary, then report a
    // failure before the server processes the explicit Mute mic → Start pair.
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
    // Retain callbacks independently of DOM handlers, as if the browser
    // had already queued their delivery when the document was frozen.
    await page.evaluate(() => {
      window.sockets = [];
      window.WebSocket = new Proxy(window.WebSocket, {
        construct(target, args) {
          const socket = Reflect.construct(target, args);
          window.sockets.push(socket);
          return socket;
        }
      });
      window.saveCallbacks = () => {
        const old = window.sockets.at(-1);
        const { onopen, onmessage, onerror, onclose } = old;
        const send = old.send.bind(old);
        window.staleAuth = 0;
        old.send = data => {
          if (typeof data === "string" && JSON.parse(data).type === "auth") ++window.staleAuth;
          return send(data);
        };
        window.replayStale = () => {
          onopen.call(old);
          onmessage.call(old, { data: new ArrayBuffer(48000) });
          for (const update of [
            { type: "ready", voice: true, tts: true, live: true, platform: "late" },
            { type: "tasks", items: [{ id: 123, status: "running", objective: "Stale job", output: "" }] },
            { type: "native_stop", id: 999 }
          ]) onmessage.call(old, { data: JSON.stringify(update) });
          onerror.call(old);
          onclose.call(old);
        };
      };
    });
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
    assert.deepEqual(await activity(), quiet("starting"));
    assert.equal(await mic.getAttribute("aria-pressed"), "true");
    const before = commands.length;
    await nativeStop(71);
    assert.deepEqual(await activity(), quiet("off"));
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
    await page.clock.resume();

    // Standalone freeze/resume during permission. A late grant after
    // restoration must stop its own track, without touching fresh capture.
    await page.evaluate(() => {
      window.grantPermission = null;
      window.delayPermission = true;
      window.saveCallbacks();
    });
    await mic.click();
    await page.waitForFunction(() => !!window.grantPermission);
    const sessions = voices.length;
    const suspended = commands.length;
    assert.deepEqual(await page.evaluate(() => {
      document.dispatchEvent(new Event("freeze"));
      window.replayStale();
      document.querySelector("#reconnect").click();
      return [window.staleAuth, document.querySelector("#mic").disabled,
        document.querySelector("#connection").classList.contains("online"),
        document.querySelector("#task-list").childElementCount, window.sockets.length];
    }), [0, true, false, 0, 1]);
    await page.evaluate(() => document.dispatchEvent(new Event("resume")));
    await page.locator("#connection.online").waitFor();
    assert.equal(await mic.getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator("#speaker").getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator("#stream").isChecked(), false);
    await start();
    ack(true);
    await page.evaluate(() => window.grantPermission());
    await page.waitForFunction(() => window.tracks.at(-2).readyState === "ended");
    assert.equal((await tracks()).at(-1), "live");
    assert.equal(voices.length, sessions + 1);
    assert.deepEqual(voices.at(-1), [false]);
    assert.deepEqual(commands.slice(suspended), [{ type: "stop" }, { type: "mic", enabled: true }]);

    await page.locator("#speaker").click();
    speak("Active after resume");
    await page.getByText("Active after resume", { exact: true }).waitFor();
    await page.evaluate(() => { window.longSourceStopped = false; });
    wire.send(Buffer.alloc(240000, 32));
    send({ type: "tasks", items: [{ id: 8, status: "running", objective: "First profile", output: "" }] });
    send({ type: "action", id: 42, status: "approval", ms: 0,
      action: { kind: "type_text", app: "editor", text: "Review before leaving" } });
    await page.locator("#approval").waitFor();
    assert.deepEqual(await page.evaluate(() => {
      const count = window.sourceStarts;
      window.replayStale();
      window.dispatchEvent(new Event("blur"));
      document.dispatchEvent(new Event("visibilitychange"));
      return [window.staleAuth, window.sourceStarts - count, window.tracks.at(-1).readyState,
        document.querySelector("#approval").hidden, window.longSourceStopped];
    }), [0, 0, "live", false, false]);

    // Full history-cache sequence. Capture, playback, timers and all old
    // controls must be revoked synchronously, before a close callback runs.
    const leaving = commands.length;
    assert.deepEqual(await page.evaluate(() => {
      window.saveCallbacks();
      window.oldApprove = document.querySelector("#approval button:last-child");
      window.oldCancel = document.querySelector("#task-list button");
      document.querySelector("#objective").value = "Unsent task";
      document.querySelector("#stream").click();
      const input = document.querySelector("#text");
      input.value = "Unsent keyboard command";
      input.dispatchEvent(new Event("input"));
      window.dispatchEvent(new PageTransitionEvent("pagehide", { persisted: true }));
      document.dispatchEvent(new Event("freeze"));
      document.dispatchEvent(new Event("resume"));
      window.replayStale();
      return [window.sockets.length, window.staleAuth, window.tracks.at(-1).readyState,
        window.longSourceStopped, document.querySelector("#approval").hidden,
        document.querySelector("#task-list").childElementCount, document.querySelector("#objective").disabled,
        input.disabled, input.value, document.querySelector("#stream").checked];
    }), [2, 0, "ended", true, true, 0, true, true, "", false]);
    await page.evaluate(() => {
      window.dispatchEvent(new PageTransitionEvent("pageshow", { persisted: true }));
      document.dispatchEvent(new Event("resume"));
    });
    await page.locator("#connection.online").waitFor();
    send({ type: "tasks", items: [{ id: 8, status: "running", objective: "Second profile", output: "" }] });
    await page.locator("#task-toggle").filter({ hasText: "Tasks (1)" }).waitFor();
    await page.evaluate(() => {
      window.replayStale();
      window.oldApprove.click();
      window.oldCancel.click();
    });
    await nativeStop(75);
    assert.deepEqual(commands.slice(leaving), [{ type: "stop" }, { type: "ack_stop", id: 75 }]);
    assert.equal(voices.length, sessions + 2);
    assert.deepEqual(voices.at(-1), [false]);
    assert.equal(await page.locator("#objective").inputValue(), "");
    assert.equal(await page.locator("#stream").isChecked(), false);
    assert.equal(await mic.getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator("#speaker").getAttribute("aria-pressed"), "false");
    assert.equal(await page.locator("#task-list").getByText("Stale job").count(), 0);
    assert.ok((await tracks()).every(state => state === "ended"));
    stopped();

    // Close the routed socket, retaining the browser callback until after
    // reconnect. Seeing the transport leave OPEN must be enough on its own.
    async function holdClose() {
      await page.evaluate(() => {
        const socket = window.sockets.at(-1);
        const closed = socket.onclose;
        window.releaseClose = () => closed.call(socket);
        socket.onclose = socket.onerror = null;
      });
      await wire.close();
      await page.locator("#reconnect").waitFor();
      assert.equal(await page.locator("#connection.online").count(), 0);
    }
    async function reconnect() {
      await page.locator("#reconnect").click();
      await page.locator("#connection.online").waitFor();
      await page.evaluate(() => window.releaseClose());
      assert.equal(await page.locator("#connection.online").count(), 1);
      assert.equal(await mic.getAttribute("aria-pressed"), "false");
    }
    await page.locator("#speaker").click();
    await start();
    ack(true);
    speak("Before transport loss");
    await page.getByText("Before transport loss", { exact: true }).waitFor();
    await page.evaluate(() => { window.longSourceStopped = false; });
    wire.send(Buffer.alloc(240000, 32));
    send({ type: "action", id: 67, status: "approval", ms: 0,
      action: { kind: "type_text", app: "editor", text: "Disconnected review" } });
    await page.locator("#approval").waitFor();
    await holdClose();
    assert.equal((await tracks()).at(-1), "ended");
    assert.equal(await page.evaluate(() => window.longSourceStopped), true);
    assert.equal(await page.locator("#approval").isVisible(), false);
    await reconnect();

    // No packets or user input to expose this disconnect. Invalidate the
    // outstanding permission before a replacement controller comes online.
    await page.evaluate(() => {
      window.grantPermission = null;
      window.delayPermission = true;
    });
    await mic.click();
    await page.waitForFunction(() => !!window.grantPermission);
    await holdClose();
    await reconnect();
    await page.evaluate(() => window.grantPermission());
    await page.waitForFunction(() => window.tracks.at(-1).readyState === "ended");
    assert.equal(await mic.getAttribute("aria-pressed"), "false");

    // A failed Stop write must not abort local capture cleanup.
    await start();
    ack(true);
    await page.evaluate(() => {
      const socket = window.sockets.at(-1);
      const send = socket.send.bind(socket);
      socket.send = data => {
        if (typeof data === "string" && JSON.parse(data).type === "stop") {
          throw new DOMException("Transport lost", "InvalidStateError");
        }
        return send(data);
      };
      document.querySelector("#stop").click();
    });
    assert.equal((await tracks()).at(-1), "ended");
    assert.equal(await page.locator("#reconnect").isVisible(), true);
    assert.deepEqual(pulses, [], "Legacy helpers must not receive heartbeat messages");

    // Hold one-second timers well beyond the deadline, as can happen
    // while another application is in front. Real worklet frames must
    // maintain a healthy connection without sending a ping per packet.
    heartbeatMode = "healthy";
    await page.evaluate(() => {
      window.timer = window.setTimeout;
      window.throttled = 0;
      window.setTimeout = (fn, delay, ...args) => {
        if (delay >= 950 && delay <= 1000) {
          ++window.throttled;
          delay = 30000;
        }
        return window.timer(fn, delay, ...args);
      };
    });
    await page.locator("#reconnect").click();
    await page.getByText("healthy pulse 1", { exact: true }).waitFor({ timeout: 1500 });
    await start();
    ack(true);
    await page.evaluate(() => {
      Object.defineProperty(document, "hidden", { configurable: true, value: true });
      document.dispatchEvent(new Event("visibilitychange"));
    });
    await page.getByText("healthy pulse 6", { exact: true }).waitFor({ timeout: 7500 });
    assert.equal((await tracks()).at(-1), "live");
    assert.equal(pulses.length, 6);
    assert.ok(await page.evaluate(() => {
      window.setTimeout = window.timer;
      delete document.hidden;
      document.dispatchEvent(new Event("visibilitychange"));
      const old = window.sockets.at(-1);
      const stale = old.onmessage;
      window.echoFromOld = id => stale.call(old, { data: JSON.stringify({ type: "heartbeat", id }) });
      return window.throttled > 0;
    }));
    await wire.close();
    await page.locator("#reconnect").waitFor();

    // The socket remains OPEN and delivers traffic but no valid echo.
    // Foreground commands need not wait. Lose the connection during a
    // pending permission and deliver a correct ID on the obsolete socket.
    heartbeatMode = "stale";
    const mark = commands.length;
    await page.locator("#reconnect").click();
    await page.getByText("stale pulse 1", { exact: true }).waitFor();
    await page.locator("#text").fill("Immediate command");
    await page.locator("#text").press("Enter");
    await nativeStop(76);
    stopped();
    assert.deepEqual(commands.slice(mark), [
      { type: "text", text: "Immediate command", final: true }, { type: "ack_stop", id: 76 }
    ]);
    await page.evaluate(() => {
      window.grantPermission = null;
      window.delayPermission = true;
    });
    await mic.click();
    await page.waitForFunction(() => !!window.grantPermission);
    await page.getByText("stale pulse 3", { exact: true }).waitFor();
    assert.equal(await page.evaluate(id => {
      window.echoFromOld(id);
      return window.sockets.at(-1).readyState;
    }, pulses.at(-1)), 1);
    await page.locator("#reconnect").waitFor({ timeout: 3200 });
    await page.locator("#notice").filter({ hasText: "stopped responding" }).waitFor();
    assert.equal(await mic.getAttribute("aria-pressed"), "false");
    assert.ok(pulses.every((id, i) => Number.isSafeInteger(id) && (!i || id > pulses[i - 1])));
    assert.equal(voices.at(-1).length, 1);
    heartbeatMode = "healthy";
    remote = true;
    await page.locator("#reconnect").click();
    await page.getByText("healthy pulse 1", { exact: true }).waitFor();
    await page.evaluate(() => window.grantPermission());
    await page.waitForFunction(() => window.tracks.every(track => track.readyState === "ended"));
    assert.equal(await mic.getAttribute("aria-pressed"), "false");
    await nativeStop(77);
    assert.deepEqual(commands.slice(mark + 2), [{ type: "stop" }, { type: "ack_stop", id: 77 }]);
    stopped();

    // A private recognition outage preserves the controller and device.
    // Only a fresh onset after recovery can authorize another voice turn.
    const link = state => send({ type: "speech_link", state });
    const hint = page.locator("#speech-link[role=status]");
    const review = { type: "action", id: 92, status: "approval", ms: 0,
      action: { kind: "type_text", app: "editor", text: "Speech review" } };
    const job = { id: 9, status: "running", objective: "Independent job", output: "" };
    const speaker = page.locator("#speaker");
    if (await speaker.getAttribute("aria-pressed") !== "true") await speaker.click();
    const startRemote = commands.length;
    await start();
    ack(true);
    const granted = await tracks();
    send({ type: "tasks", items: [job] });
    send({ type: "error", message: "Separate notice" });
    speak("Request before outage");
    send({ type: "reply", text: "Partial response", final: false });
    await page.evaluate(() => { window.longSourceStopped = false; });
    wire.send(Buffer.alloc(240000, 32));
    send(review);
    await page.locator("#approval").waitFor();
    assert.deepEqual((await activity()).slice(4), ["1", "1", "1"], "Speaking, approval and error can overlap");
    const started = await page.evaluate(() => {
      window.oldApprove = document.querySelector("#approval button:last-child");
      return window.sourceStarts;
    });
    link("reconnecting");
    await hint.filter({ hasText: "speech is discarded" }).waitFor();
    assert.deepEqual(await activity(), ["paused", "0", "0", "0", "0", "0", "1"]);
    assert.equal(await page.evaluate(() => window.longSourceStopped), true);
    assert.equal(await page.locator("#approval").isVisible(), false);
    await page.evaluate(() => window.oldApprove.click());
    assert.equal(await page.locator(".assistant.cut").filter({ hasText: "Partial response" }).count(), 1);
    send({ type: "clear_audio" });
    send({ type: "state", state: "listening" });
    link("waiting");
    await hint.filter({ hasText: "Pause speaking" }).waitFor();
    assert.equal(await page.locator("#status").textContent(), "Speech paused");
    watchPCM = true;
    await page.getByText("PCM continued", { exact: true }).waitFor();
    speak("Discarded request");
    send(review);
    link("reconnecting");
    await hint.filter({ hasText: "Reconnecting" }).waitFor();
    link("waiting");
    link("ready");
    send({ type: "transcript", text: "Obsolete final", final: true });
    wire.send(Buffer.alloc(960, 32));
    send({ type: "tasks", items: [{ ...job, status: "done", output: "Finished independently" }] });
    await page.locator("#worker-result").filter({ hasText: "Background result ready" }).waitFor();
    assert.match(await hint.textContent(), /Speech ready.*won’t replay/);
    assert.equal(await page.locator("#notice span").textContent(), "Separate notice");
    assert.equal(await page.locator("#approval").isVisible(), false);
    assert.equal(await page.locator("#messages").filter({ hasText: /Discarded request|Obsolete final/ }).count(), 0);
    assert.equal(await page.evaluate(() => window.sourceStarts), started);
    assert.deepEqual(await tracks(), granted);
    assert.deepEqual(commands.slice(startRemote), [{ type: "mic", enabled: true }]);
    speak("After a fresh onset");
    await page.getByText("After a fresh onset", { exact: true }).waitFor();
    await page.waitForFunction(n => window.sourceStarts === n + 1, started);
    assert.equal(await hint.textContent(), "");

    // A break during an unfinished request clears the proposal. Typing
    // is still available, and delayed recovery events cannot revive it.
    send({ type: "clear_audio" });
    send({ type: "state", state: "hearing" });
    send({ type: "transcript", text: "Unfinished voice", final: false });
    send({ type: "preview", actions: [{ kind: "open_app", app: "notes" }] });
    await page.locator("#tentative").waitFor();
    assert.deepEqual(await activity(), ["listening", "1", "0", "0", "0", "0", "1"],
      "A tentative action during transcription must not appear as running");
    link("reconnecting");
    await hint.filter({ hasText: "Reconnecting" }).waitFor();
    assert.equal(await page.locator("#tentative").isVisible(), false);
    assert.equal(await page.locator(".user.cut").filter({ hasText: "Unfinished voice" }).count(), 1);
    const duringOutage = commands.length;
    await page.locator("#text").fill("Typed during outage");
    await page.locator("#text").press("Enter");
    // A delayed recognition matching the typed repeat byte for byte can
    // arrive before the helper has processed the keyboard override's Stop.
    const beforeRepeat = await page.evaluate(() => window.sourceStarts);
    link("waiting");
    link("ready");
    speak("Typed during outage");
    send({ ...review, id: 93 });
    send({ type: "metric", label: "Before keyboard echo", ms: 1 });
    await page.getByText("Before keyboard echo", { exact: true }).waitFor();
    assert.equal(await page.locator("#messages").getByText("Typed during outage").count(), 0);
    assert.equal(await page.locator("#approval").isVisible(), false);
    assert.equal(await page.evaluate(() => window.sourceStarts), beforeRepeat);
    stopped();
    link("ready");
    send({ type: "state", state: "hearing" });
    send({ type: "transcript", text: "Typed during outage", final: true });
    await page.getByText("Typed during outage", { exact: true }).waitFor();
    assert.equal(await hint.textContent(), "");
    assert.equal((await tracks()).at(-1), "ended");
    assert.deepEqual(commands.slice(duringOutage), [
      { type: "stop" }, { type: "text", text: "Typed during outage", final: true }
    ]);
    await start();
    ack(true);
    link("reconnecting");
    await hint.filter({ hasText: "Reconnecting" }).waitFor();
    await page.locator("#stop").click();
    assert.equal(await hint.textContent(), "");
    stopped();

    // Spoken Stop is a device shutdown, not a recoverable link failure.
    // It must explain even a mistaken partial until an explicit restart.
    async function checkStopPanel() {
      await page.getByRole("button", { name: "Start mic", exact: true }).waitFor();
      assert.equal(await hint.getAttribute("aria-live"), "polite");
      assert.equal(await hint.getAttribute("aria-atomic"), "true");
      // Text content alone can pass with a hidden hint, a clipped second
      // line or another panel covering the restart control.
      assert.deepEqual(await page.evaluate(() => {
        const clipped = [];
        if (document.documentElement.scrollWidth > innerWidth) clipped.push("page");
        for (const id of ["status", "speech-link", "mic", "stop"]) {
          const el = document.getElementById(id);
          const range = document.createRange();
          range.selectNodeContents(el);
          const rects = el.matches("button") ? [el.getBoundingClientRect()] : [...range.getClientRects()];
          if (!rects.length || rects.some(r => !r.width || !r.height ||
              r.left < 0 || r.top < 0 || r.right > innerWidth || r.bottom > innerHeight ||
              !el.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2)))) {
            clipped.push(id);
          }
        }
        return clipped;
      }), []);
    }
    for (const [phrase, final, expected] of [
      ["never mind", false, "Heard “never mind”."],
      ["stop", true, "Heard “stop”."],
      ["stop everything", false, "Heard “stop everything”."],
      [undefined, false, "Heard a stop command."],
      ["private provider text", false, "Heard a stop command."]
    ]) {
      const beforeStart = commands.length;
      await start();
      assert.equal(await hint.textContent(), "");
      ack(true);
      send({ type: "clear_audio" });
      send({ type: "state", state: "hearing" });
      const text = final ? "Stop!" : phrase === "stop everything" ? "Stop everything." : "Never mind.";
      send({ type: "transcript", text, final });
      if (final) send({ type: "state", state: "thinking" });
      send({ type: "mic", enabled: false, reason: "spoken_stop", phrase });
      send({ type: "clear_audio" });
      send({ type: "state", state: "idle" });
      link("ready");
      const label = "Stopped capture " + beforeStart;
      send({ type: "metric", label, ms: 1 });
      await page.getByText(label, { exact: true }).waitFor();
      assert.equal(await hint.textContent(), expected + " The mic is off. Select Start mic to resume.");
      assert.equal(await mic.getAttribute("aria-describedby"), "speech-link");
      assert.equal(await mic.getAttribute("aria-pressed"), "false");
      assert.equal(await mic.locator("span").textContent(), "Start mic");
      assert.equal(await page.locator("#status").textContent(), "Microphone off");
      assert.deepEqual(await activity(), quiet("off"));
      if (phrase === "never mind") {
        await checkStopPanel();
        await page.setViewportSize({ width: 375, height: 812 });
      }
      await checkStopPanel();
      assert.ok((await tracks()).every(state => state === "ended"));
      assert.deepEqual(commands.slice(beforeStart), [{ type: "mic", enabled: true }]);
    }
    await start();
    ack(true);
    link("reconnecting");
    await hint.filter({ hasText: "Reconnecting" }).waitFor();
    await wire.close();
    await page.locator("#reconnect").waitFor();
    assert.equal(await hint.textContent(), "");
    assert.equal((await tracks()).at(-1), "ended");

    // Legacy private helpers above use mic:true. A local helper must keep
    // using that command even if it happens to advertise the new flag.
    heartbeatMode = undefined;
    micPrepare = true;
    remote = false;
    const local = commands.length;
    await page.locator("#reconnect").click();
    await page.locator("#connection.online").waitFor();
    await start();
    ack(true);
    await nativeStop(78);
    assert.deepEqual(commands.slice(local), [{ type: "mic", enabled: true }, { type: "ack_stop", id: 78 }]);
    stopped();
    await wire.close();
    await page.locator("#reconnect").waitFor();

    remote = true;
    const prepared = commands.length;
    await page.locator("#reconnect").click();
    await page.locator("#connection.online").waitFor();
    // Record ordering in the browser too. A socket observer alone cannot
    // prove that preparation preceded the call to getUserMedia.
    await page.evaluate(() => {
      const socket = window.sockets.at(-1);
      const send = socket.send.bind(socket);
      const log = window.preflight = [];
      let active = false;
      socket.send = raw => {
        if (typeof raw === "string") {
          const command = JSON.parse(raw);
          if (command.type !== "tts") log.push(command);
          if (command.type === "mic_start") active = true;
          if (["mic", "stop", "ack_stop", "mic_prepare"].includes(command.type)) active = false;
        } else if (!active) log.push("unexpected PCM");
        return send(raw);
      };
    });
    const log = () => page.evaluate(() => window.preflight);
    const ids = new Set();
    async function pending(deny = false) {
      await page.evaluate(deny => {
        window.grantPermission = window.denyPermission = null;
        window.delayDenial = deny;
        window.delayPermission = !deny;
      }, deny);
      const mark = (await log()).length;
      await mic.click();
      await page.waitForFunction(() => !!(window.grantPermission || window.denyPermission));
      const events = (await log()).slice(mark);
      const id = events[0]?.id;
      assert.ok(Number.isSafeInteger(id) && id > 0 && !ids.has(id));
      ids.add(id);
      assert.deepEqual(events, [{ type: "mic_prepare", id }, "permission"]);
      return id;
    }
    const release = async () => {
      await page.evaluate(() => window.grantPermission());
      await page.waitForFunction(() => window.tracks.at(-1).readyState === "ended");
    };
    const denied = await pending(true);
    await page.evaluate(() => window.denyPermission());
    await page.locator("#notice").filter({ hasText: "Synthetic denial" }).waitFor();
    assert.deepEqual((await log()).at(-1), { type: "mic_cancel", id: denied });

    // Cancel two pending requests. Resolve both after the next grant.
    const oldDenial = await pending(true);
    await page.evaluate(() => { window.staleDenial = window.denyPermission; });
    await mic.click();
    assert.deepEqual((await log()).at(-1), { type: "mic_cancel", id: oldDenial });
    const oldGrant = await pending();
    await mic.click();
    assert.deepEqual((await log()).at(-1), { type: "mic_cancel", id: oldGrant });
    await start();
    const fresh = (await log()).at(-1).id;
    assert.ok(Number.isSafeInteger(fresh) && !ids.has(fresh));
    ids.add(fresh);
    assert.deepEqual((await log()).slice(-3), [
      { type: "mic_prepare", id: fresh }, "permission", { type: "mic_start", id: fresh }
    ]);
    ack(true);
    await page.evaluate(() => { window.staleDenial(); window.grantPermission(); });
    await page.waitForFunction(() => window.tracks.at(-2).readyState === "ended");
    assert.equal((await tracks()).at(-1), "live");
    assert.equal(await page.locator("#notice").isVisible(), false);
    speak("Prepared private speech");
    await page.getByText("Prepared private speech", { exact: true }).waitFor();
    assert.deepEqual((await log()).at(-1), { type: "mic_start", id: fresh });
    await mic.click();
    assert.deepEqual((await log()).at(-1), { type: "mic", enabled: false });

    const nextGrant = await pending();
    await page.evaluate(() => window.grantPermission());
    await mic.locator("span").filter({ hasText: "Mute mic" }).waitFor();
    assert.deepEqual((await log()).at(-1), { type: "mic_start", id: nextGrant });
    ack(false); // delayed off for the previous start
    ack(true);
    speak("Prepared restart");
    await page.getByText("Prepared restart", { exact: true }).waitFor();
    await page.locator("#stop").click();
    stopped();

    // Each of these already invalidates the reservation in the helper.
    // A stale grant must neither send mic_start nor add a second cancel.
    await pending();
    await page.locator("#stop").click();
    stopped();
    await release();
    assert.deepEqual((await log()).slice(-2), ["permission", { type: "stop" }]);
    await pending();
    await page.locator("#text").fill("Typed override");
    await page.locator("#text").press("Enter");
    await release();
    assert.deepEqual((await log()).slice(-3), [
      "permission", { type: "stop" }, { type: "text", text: "Typed override", final: true }
    ]);
    stopped();
    await pending();
    await nativeStop(79);
    stopped();
    await release();
    assert.deepEqual((await log()).slice(-2), ["permission", { type: "ack_stop", id: 79 }]);

    // Completed speech can hand off its verified window to typed input.
    // Stop would clear that context. Exercise both first-send paths, with
    // output still queued and the mic-off acknowledgement held back.
    await page.setViewportSize({ width: 1280, height: 840 });
    if (await speaker.getAttribute("aria-pressed") !== "true") await speaker.click();
    const draft = page.locator("#text");
    const streaming = page.locator("#stream");
    async function fence(label) {
      send({ type: "metric", label, ms: 1 });
      await page.getByText(label, { exact: true }).waitFor();
    }
    function receipt(id, layout) {
      const action = { kind: "snap_window", app: "calculator", layout };
      send({ type: "action", id, action, status: "running", ms: 1 });
      send({ type: "action", id, action, status: "done", ms: 2, detail: "Preview only. No desktop changes." });
    }
    for (const [stream, layout, id] of [[false, "right", 110], [true, "top_right", 112]]) {
      await streaming.setChecked(stream);
      await start();
      ack(true);
      speak("Move Calculator to the left.");
      receipt(id, "left");
      send({ type: "reply", text: "Calculator on the left.", final: true });
      send({ type: "state", state: "listening" });
      await page.evaluate(() => { window.longSourceStopped = false; });
      wire.send(Buffer.alloc(240000, 32));
      await fence("Queued answer " + id);
      const count = await page.evaluate(() => window.sourceStarts);
      const offset = (await log()).length;
      const side = layout.replace("_", " ");
      const text = "Move it to the " + side + ".";
      const first = { type: "text", text, final: !stream };
      const expected = [{ type: "mic", enabled: false }, first];
      await draft.fill(text);
      if (!stream) await draft.press("Enter");
      await page.waitForFunction(n => window.preflight.length >= n + 2, offset);
      assert.deepEqual((await log()).slice(offset), expected);
      assert.equal((await tracks()).at(-1), "ended");
      assert.equal(await page.evaluate(() => window.longSourceStopped), true);

      // A delayed ASR frame may match the exact keyboard draft. Neither
      // that frame nor its queued answer belongs to the new typed turn.
      send({ type: "transcript", text, final: !stream });
      send({ type: "reply", text: "Obsolete queued reply", final: false });
      wire.send(Buffer.alloc(960, 32));
      await fence("Delayed speech " + id);
      const user = page.locator("#messages .user").filter({ hasText: text });
      assert.equal(await user.count(), 0);
      assert.equal(await page.getByText("Obsolete queued reply").count(), 0);
      assert.equal(await page.evaluate(() => window.sourceStarts), count);

      ack(false);
      send({ type: "state", state: "idle" });
      send({ type: "clear_audio" });
      send({ type: "state", state: "hearing" });
      if (stream) {
        send({ type: "transcript", text, final: false });
        await user.waitFor();
        await draft.press("Enter");
        expected.push({ ...first, final: true });
      }
      assert.deepEqual((await log()).slice(offset), expected);
      send({ type: "transcript", text, final: true });
      receipt(id + 1, layout);
      send({ type: "reply", text: "Calculator on the " + side + ".", final: true });
      send({ type: "state", state: "idle" });
      await page.getByText("Calculator on the " + side + ".", { exact: true }).waitFor();
      assert.equal(await user.count(), 1);
      assert.equal(await page.locator("#steps .done")
        .getByText("Move Calculator to the " + side, { exact: true }).count(), 1);
    }

    // No handoff during voice work, even if the helper reports listening
    // while a reply is still partial or a restarted grant is unconfirmed.
    await streaming.uncheck();
    for (const state of ["hearing", "thinking", "partial", "restarting"]) {
      await start();
      ack(true);
      speak("Unfinished " + state);
      if (state === "partial" || state === "restarting") {
        send({ type: "reply", text: "Answer " + state, final: state !== "partial" });
        send({ type: "state", state: "listening" });
      } else if (state === "thinking") send({ type: "state", state });
      await fence("Voice state " + state);
      if (state === "restarting") {
        await mic.click();
        await start();
      }
      const offset = (await log()).length;
      const text = "Override " + state;
      await draft.fill(text);
      await draft.press("Enter");
      assert.deepEqual((await log()).slice(offset), [
        { type: "stop" }, { type: "text", text, final: true }
      ]);
      if (state === "restarting") { ack(false); ack(true); }
      stopped();
      await fence("Stopped " + state);
      assert.equal((await tracks()).at(-1), "ended");
    }

    assert.deepEqual(commands.slice(prepared), (await log()).filter(item => item !== "permission"));
    const disconnect = commands.length;
    const lost = await pending();
    await wire.close();
    await page.locator("#reconnect").waitFor();
    await page.locator("#reconnect").click();
    await page.locator("#connection.online").waitFor();
    await release();
    await nativeStop(80);
    assert.deepEqual(commands.slice(disconnect), [{ type: "mic_prepare", id: lost }, { type: "ack_stop", id: 80 }]);
    assert.ok((await tracks()).every(state => state === "ended"));

    // Reconnected panels can receive every Chrome mode. Keep explicit
    // placement, pinned follow-ups and fresh window creation distinct.
    const chrome = [
      ["open", "Open Chrome"],
      ["new_window", "Open a new Chrome window"],
      ["pair", "Open two new Chrome windows side by side"],
      [{ new_window_at: "left" }, "Open a new Chrome window on the left"],
      [{ open_at: "bottom_right" }, "Open Chrome on the bottom right"],
      [{ new_window_at: "maximize" }, "Open a new Chrome window and maximize it"],
      [{ place: "top_right" }, "Move the existing Chrome window to the top right"],
      [{ follow: "right" }, "Move the same Chrome window to the right"],
      [{ follow: "maximize" }, "Maximize the same Chrome window"],
      [{ unknown_mode: "left" }, "Chrome window action"]
    ];
    for (const [index, [mode]] of chrome.entries()) {
      const action = { kind: "chrome", mode };
      for (const status of ["running", "done"]) {
        send({ type: "action", id: 200 + index, action, status, ms: 1 });
      }
    }
    await fence("Chrome receipts");
    assert.deepEqual(await page.locator("#steps .done strong").allTextContents(), chrome.map(([, label]) => label));
    assert.deepEqual(errors, []);
    console.log("Mic restart, spoken Stop at desktop and 375px, native Stop, permission, freeze, history cache, delayed close, heartbeat, private preflight, speech recovery and typed follow-ups passed.");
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
