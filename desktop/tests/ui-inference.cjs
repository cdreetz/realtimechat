// Run directly for a fully intercepted browser test, or from ui-work.cjs
// against the packaged helper's static UI. The socket never reaches a server.
const assert = require("node:assert/strict");
const { join } = require("node:path");

async function testInference(browser, url) {
  const origin = url ? new URL(url).origin : "http://127.0.0.1:19000";
  assert.equal(new URL(origin).hostname, "127.0.0.1");
  const page = await browser.newPage({ serviceWorkers: "block", viewport: { width: 1080, height: 780 } });
  page.setDefaultTimeout(5000);
  const errors = [], requests = [];
  page.on("pageerror", error => errors.push(error.message));
  await page.addInitScript(() => {
    window.captureAttempts = 0;
    navigator.mediaDevices.getUserMedia = async () => {
      ++window.captureAttempts;
      throw Error("Unexpected capture");
    };
  });
  await page.route("**/*", route => {
    const resource = new URL(route.request().url());
    if (resource.origin !== origin || !["/", "/style.css", "/app.js", "/audio.js"].includes(resource.pathname)) {
      if (resource.origin === origin && resource.pathname === "/favicon.ico") return route.fulfill({ status: 204 });
      errors.push("Unexpected network request");
      return route.abort();
    }
    if (url) return route.continue();
    const file = resource.pathname === "/" ? "index.html" : resource.pathname.slice(1);
    return route.fulfill({ path: join(__dirname, "../ui", file) });
  });

  let wire, model = "local", settings = {}, stops = 0;
  const send = message => wire.send(JSON.stringify(message));
  const decisions = [];
  const scan = { kind: "inspect_window", target: "window 1" };
  const controls = [{ number: 1, role: "button", label: "<i>Undo</i>" }];
  const found = { type: "action", id: 11, status: "done", action: scan, controls,
    detail: "Found one control.", owner: "Example" };
  const press = { type: "action", id: 12, status: "approval", action: { kind: "press_control", number: 1 },
    detail: "Example · button “<i>Undo</i>”", remaining_ms: 30000 };
  const disclose = { ...found, id: 13, status: "approval", action: { ...scan, goal: "find undo." },
    detail: "Share with Test Planner?", remaining_ms: 25000 };
  await page.routeWebSocket("**/*", socket => {
    wire = socket;
    socket.onMessage(raw => {
      if (typeof raw !== "string") return errors.push("Unexpected microphone frame");
      const m = JSON.parse(raw);
      if (m.type === "auth") {
        send({ type: "ready", live: false, agent: true, tasks: true, model,
          platform: "linux", voice: false, local_asr: false, tts: false, ...settings });
      } else if (m.type === "text") {
        requests.push(m);
        send({ ...m, type: "transcript" });
        if (m.text === "List my windows") send(listing);
        else if (m.text === "Inspect window 1") send(found);
        else if (m.text === "Click control 1") send(press);
        else if (m.text === "In window 1, find undo.") send(disclose);
        else send({ type: "action", status: "done", id: 1, action: { kind: "open_app", app: "calculator" } });
      } else if (m.type === "approve") {
        decisions.push(m);
        if (m.id === disclose.id && m.allow) {
          send({ type: "action", id: m.id, status: "running", action: disclose.action });
          send({ type: "action", id: m.id, status: "done", action: disclose.action });
          send({ ...press, id: 14 });
        } else send({ ...press, id: m.id, status: m.allow ? "done" : "cancelled" });
      } else if (m.type === "stop" && settings.remote) {
        stops++;
        send({ type: "tasks", items: [] });
      } else if (m.type !== "tts" || (m.enabled && !settings.tts)) errors.push("Unexpected command " + m.type);
    });
  });

  const bar = page.locator("#inference");
  const listing = { type: "action", status: "done", id: 9, action: {kind: "list_windows"},
    windows: [{number: 1, owner: "<i>Slack</i>", focused: true}, {number: 2, owner: "Notes", focused: false}] };
  const badge = page.locator("#model-toggle");
  const details = page.locator("#pipeline");
  const labels = { loading: "loading", warming: "warming up", restarting: "restarting",
    ready: "ready", failed: "failed", standby: "on standby" };
  async function update(foreground, background) {
    send({ type: "inference", foreground, background });
    for (const [id, role, state] of [["foreground", "Planner", foreground], ["background", "Workers", background]]) {
      const indicator = bar.locator("#" + id + '[data-state="' + state + '"]');
      await indicator.waitFor();
      assert.equal(await indicator.textContent(), role + " " + labels[state]);
    }
    assert.equal(await page.locator("#model").textContent(), "Local GGUF");
    assert.equal(await page.locator("#command-hint").isVisible(), foreground !== "ready");
    assert.equal(await page.locator("#status").textContent(), "Keyboard mode");
    assert.equal(await page.locator("#stop").isEnabled(), true);
  }
  async function empty() {
    assert.equal((await bar.textContent()).trim(), "");
    assert.equal(await bar.locator("[data-state]").count(), 0);
    assert.equal(await bar.isVisible(), false);
  }
  async function reconnect(nextModel, nextSettings = {}) {
    await wire.close();
    await page.locator("#reconnect").waitFor();
    await empty();
    assert.equal(await page.locator("#model").textContent(), "");
    assert.equal(await badge.isVisible(), false);
    assert.equal(await badge.getAttribute("aria-expanded"), "false");
    assert.equal(await details.isVisible(), false);
    assert.deepEqual(await details.locator("dd[id]").allTextContents(), ["", "", "", ""]);
    model = nextModel;
    settings = nextSettings;
    await page.locator("#reconnect").click();
    await page.locator("#connection.online").waitFor();
    await empty();
    assert.equal(await page.locator("#model").textContent(), settings.agent === false ? "Local commands" : nextModel);
    assert.equal(await page.locator("#task-toggle").textContent(), "Tasks");
  }

  try {
    await page.goto(origin + "/#token=isolated-test");
    await page.locator("#connection.online").waitFor();
    // A custom endpoint can also use the model name "local".
    await empty();
    // A legacy helper supplies only the original plain badge.
    assert.equal(await badge.isDisabled(), true);
    assert.equal(await badge.innerText(), "local");
    assert.equal(await bar.getAttribute("role"), "status");
    assert.equal(await bar.getAttribute("aria-live"), "polite");
    assert.equal(await bar.getAttribute("aria-atomic"), "true");
    await update("loading", "standby");
    await update("ready", "standby");
    await update("loading", "loading");
    await update("warming", "loading");
    await update("ready", "warming");
    await update("ready", "failed");
    await update("ready", "restarting");
    await update("ready", "ready");

    await page.setViewportSize({ width: 390, height: 820 });
    await update("restarting", "restarting");
    assert.deepEqual(await page.evaluate(() => {
      const clipped = [];
      if (document.documentElement.scrollWidth > innerWidth) clipped.push("page");
      for (const id of ["model", "foreground", "background", "command-hint", "stop", "text"]) {
        const el = document.getElementById(id);
        const r = el.getBoundingClientRect();
        const hit = document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2);
        if (r.left < 0 || r.right > innerWidth || el.scrollWidth > el.clientWidth || !el.contains(hit)) {
          clipped.push(id);
        }
      }
      return clipped;
    }), []);
    await update("failed", "ready");
    assert.match(await page.locator("#command-hint").textContent(), /Window commands still work/);
    await page.locator("#text").fill("Open Calculator");
    await page.locator("#text").press("Enter");
    await page.locator("#steps li.done").filter({ hasText: "Open Calculator" }).waitFor();
    assert.deepEqual(requests, [{ type: "text", text: "Open Calculator", final: true }]);

    const running = { type: "tasks", items: [{ id: 9, status: "running", objective: "Fixture", output: "" }] };
    // The next ordered task update is a barrier for the ignored message.
    send({ type: "inference", foreground: "<b>private</b>", background: "ready" });
    send(running);
    await page.locator("#task-toggle").filter({ hasText: "Tasks (1)" }).waitFor();
    assert.equal(await page.locator("#foreground").textContent(), "Planner failed");
    await reconnect("local", { pipeline: {
      transcription: null, planner: "Local GGUF", voice: null, background: "Local worker"
    } });
    await update("ready", "ready");
    assert.equal(await badge.getAttribute("aria-controls"), "pipeline");
    await badge.getByText("Details").click();
    assert.equal(await badge.getAttribute("aria-expanded"), "true");
    assert.deepEqual(await details.locator("dd").allTextContents(), [
      "Not configured", "Local GGUF", "Local Rust rules and intent classifier", "Not configured", "Local worker"
    ]);
    const pipeline = {
      transcription: "Speech alias", planner: "<b>Alias</b>" + "x".repeat(100),
      voice: "Voice alias", background: "Independent worker"
    };
    await reconnect("remote", { pipeline, remote: true, voice: true, tts: true });
    send({ type: "inference", foreground: "ready", background: "ready" });
    send(running);
    await page.locator("#task-toggle").filter({ hasText: "Tasks (1)" }).waitFor();
    await empty();
    assert.equal(await page.locator("#model").textContent(), "remote");
    await page.setViewportSize({ width: 375, height: 667 });
    await badge.press("Enter");
    await page.getByRole("region", { name: "Configured models" }).waitFor();
    await page.keyboard.press("Tab");
    assert.equal(await details.evaluate(el => el === document.activeElement), true);
    assert.equal(await details.locator("b").count(), 0);
    assert.deepEqual(await details.locator("dd[id]").allTextContents(), [
      pipeline.transcription, pipeline.planner, "Voice alias · On", pipeline.background
    ]);
    assert.match(await details.innerText(), /aliases/);
    assert.match(await details.innerText(), /doesn’t test connections/);
    assert.equal(await details.evaluate(el => el.scrollWidth <= el.clientWidth &&
      document.documentElement.scrollWidth <= innerWidth), true);
    for (const id of ["stop", "text", "model-toggle"]) {
      assert.equal(await page.locator("#" + id).evaluate(el => {
        const r = el.getBoundingClientRect();
        return el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
      }), true, id);
    }
    await page.keyboard.press("Escape");
    await page.locator("#task-toggle").filter({ hasText: /^Tasks$/ }).waitFor();
    assert.equal(stops, 1);
    await page.locator("#speaker").click();
    assert.equal(await page.locator("#model-voice").textContent(), "Voice alias · Off");
    await badge.press("Space");
    assert.equal(await details.isVisible(), false);
    await reconnect(null, { agent: false, tasks: false, pipeline: {
      transcription: null, planner: null, voice: null, background: null
    } });
    await badge.click();
    assert.equal(await page.locator("#planner-tools").isVisible(), false);
    assert.deepEqual(await details.locator("dd[id]").allTextContents(), Array(4).fill("Not configured"));
    await reconnect("local", {live: true, remote: true});
    assert.match(await page.locator("#waiting").innerText(), /List my windows/);
    send({ type: "action", status: "failed", id: 8, action: {kind: "open_app", app: "calculator"},
      detail: "Could not verify focus." });
    await page.getByText("Could not verify focus.").waitFor();
    await page.locator("#list-windows").click();
    const list = page.locator(".window-list:not(.control-list)");
    await list.waitFor();
    assert.equal(await list.locator("i").count(), 0);
    assert.deepEqual(await list.locator("li").allTextContents(), ["<i>Slack</i>FocusedInspect", "NotesInspect"]);
    await list.getByRole("button", { name: "Inspect window 1" }).click();
    const buttons = page.locator(".control-list");
    await buttons.waitFor();
    assert.equal(await buttons.locator("i").count(), 0);
    assert.match(await buttons.innerText(), /<i>Undo<\/i>/);
    await buttons.getByRole("button", { name: "Click control 1" }).click();
    const approval = page.locator("#approval");
    await approval.getByText("Press once").waitFor();
    assert.equal(await page.locator("#list-windows").isDisabled(), true);
    assert.equal(await buttons.locator("button").count(), 0);
    assert.deepEqual(decisions, []);
    await approval.getByText("Decline").click();
    await page.locator("#steps .cancelled").last().waitFor();
    assert.deepEqual(decisions, [{type: "approve", id: 12, allow: false}]);
    await page.locator("#text").fill("In window 1, find undo.");
    await page.locator("#text").press("Enter");
    await approval.getByText("Share once").waitFor();
    assert.equal(await approval.locator("i").count(), 0);
    assert.equal(await approval.locator("pre").textContent(), "find undo.\n\n1. <i>Undo</i> · button");
    assert.equal(await approval.evaluate(el => el.scrollWidth <= el.clientWidth &&
      document.documentElement.scrollWidth <= innerWidth), true);
    await approval.getByText("Share once").click();
    await approval.getByText("Press once").waitFor();
    assert.deepEqual(decisions.slice(1), [{type: "approve", id: 13, allow: true}]);
    assert.match(await approval.innerText(), /Example · button “<i>Undo<\/i>”/);
    await approval.getByText("Press once").click();
    await page.locator("#steps .done").filter({hasText: "Press control 1"}).waitFor();
    assert.deepEqual(decisions.slice(2), [{type: "approve", id: 14, allow: true}]);
    send({ ...disclose, id: 15 });
    await approval.getByText("Share once").waitFor();
    send({ type: "action", id: 10, status: "done", action: {kind: "place_window", target: "window 2", layout: "top_right"} });
    await page.getByText("Move window 2 to the top right").waitFor();
    await page.keyboard.press("Escape");
    await page.getByText(/Numbers expired/).waitFor();
    send({ ...press, id: 16 });
    send({ type: "tasks", items: [] });
    assert.equal(await approval.isVisible(), false);
    assert.equal(await list.locator("button").count(), 0);
    await reconnect("local");
    assert.equal(await page.locator("#list-windows").isVisible(), false);
    send(listing);
    send(found);
    await page.getByText("List visible windows").waitFor();
    assert.equal(await list.count(), 0);
    assert.equal(await buttons.count(), 0);
    assert.equal(decisions.length, 3);
    assert.equal(await page.evaluate(() => window.captureAttempts), 0);
    assert.deepEqual(errors, []);
    console.log("Chromium model details, planner and worker status, narrow layout, keyboard fallback and reconnect passed.");
  } finally {
    await page.close();
  }
}

module.exports = testInference;
if (require.main === module) {
  const { chromium } = require("playwright-core");
  chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || "/usr/bin/chromium",
    args: ["--no-sandbox", "--disable-background-networking"]
  }).then(async browser => {
    try { await testInference(browser); }
    finally { await browser.close(); }
  }).catch(error => {
    console.error(error);
    process.exitCode = 1;
  });
}
