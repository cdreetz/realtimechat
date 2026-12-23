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
  const look = { kind: "look", question: "What is on my screen?" };
  const point = { kind: "point", question: "Click the blue button on my screen." };
  const file = { type: "action", status: "approval", id: 18, action: { kind: "desktop_file", corner: "top_right" },
    detail: "Open “<i>Demo</i>.txt” from the desktop?" };
  const mailPrompt = "Find the latest email from Jeff and check the weather in Austin this weekend.";
  const mailTitle = "Open Gmail search in Chrome";
  let capture, review, mail, visualPress;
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
        else if (m.text === "Minimize window 2") send({ type: "action", id: 19, status: "done",
          action: { kind: "minimize_window", target: "window 2" } });
        else if (m.text === "Inspect window 1") send(found);
        else if (m.text === "Click control 1") send(press);
        else if (m.text === "In window 1, find undo.") send(disclose);
        else if (m.text === look.question || m.text === point.question) send(capture);
        else if (m.text === "Open the file on the top right of my desktop") send(file);
        else if (m.text === mailPrompt) send(mail);
        else send({ type: "action", status: "done", id: 1, action: { kind: "open_app", app: "calculator" } });
      } else if (m.type === "approve") {
        decisions.push(m);
        if (m.id === disclose.id && m.allow) {
          send({ type: "action", id: m.id, status: "running", action: disclose.action });
          send({ type: "action", id: m.id, status: "done", action: disclose.action });
          send({ ...press, id: 14 });
        } else if (m.id === file.id) {
          send({ ...file, status: m.allow ? "done" : "cancelled" });
        } else if (m.id === mail?.id) {
          send({ type: "action", id: m.id, early: false, action: { kind: "gmail_search" },
            status: m.allow ? "done" : "cancelled" });
        } else if (m.id === capture?.id || m.id === review?.id) {
          const step = { type: "action", id: m.id, action: capture.action };
          if (m.allow) send({ ...step, status: "running" });
          send({ ...step, status: m.allow ? "done" : "cancelled" });
          if (m.id === capture.id && m.allow) send(review);
          if (m.id === review.id && m.allow && capture.action.kind === "point") send(visualPress);
        } else if (m.id === visualPress?.id) {
          send({ ...visualPress, status: m.allow ? "done" : "cancelled" });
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
  const activity = () => page.locator("#connection").evaluate(el => JSON.parse(el.dataset.activity));
  const details = page.locator("#pipeline");
  const guide = page.locator("#waiting");
  async function checkGuide(expected, absent) {
    await guide.waitFor();
    assert.equal(await guide.getAttribute("role"), "status");
    assert.equal(await guide.getAttribute("aria-atomic"), "true");
    const copy = await guide.innerText();
    for (const text of expected) assert.ok(copy.includes(text), "Missing guide text: " + text);
    assert.doesNotMatch(copy, absent);
    assert.equal(await guide.evaluate(el => {
      const panel = el.parentElement;
      const bounds = panel.getBoundingClientRect(), box = el.getBoundingClientRect();
      return panel.scrollWidth <= panel.clientWidth && box.top >= bounds.top - 1 &&
        box.bottom <= bounds.bottom + 1 && box.left >= 0 && box.right <= innerWidth &&
        document.documentElement.scrollWidth <= innerWidth;
    }), true, "The whole starting guide should fit in the desktop actions panel");
  }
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
    assert.equal(await guide.locator("strong").textContent(), "Desktop disconnected");
    assert.deepEqual(await guide.locator("p").allTextContents(), ["", ""]);
    assert.equal(await page.locator("#model").textContent(), "");
    assert.equal(await badge.isVisible(), false);
    assert.equal(await badge.getAttribute("aria-expanded"), "false");
    assert.equal(await details.isVisible(), false);
    assert.deepEqual(await details.locator("dd[id]").allTextContents(), ["", "", "", ""]);
    assert.equal(await details.locator("#model-vision").count(), 0);
    assert.equal(await details.getByText("Vision", { exact: true }).count(), 0);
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
    await checkGuide(["Preview “Open Calculator”", "without reading or changing your desktop"],
      /Session settings|List my windows|on my screen/);
    await reconnect("local", { platform: "macos" });
    await checkGuide(["Preview “Open Calculator”", "Launch only in Session settings"],
      /List my windows|on my screen/);
    assert.deepEqual(requests, [], "Mode guidance must never issue commands");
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
    assert.equal(await guide.isVisible(), false);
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
    await reconnect("local", {live: true, limited: true, remote: true});
    assert.equal(await page.locator("#mode").textContent(), "Launch only");
    assert.match(await page.locator("#hint").innerText(), /Launch only/);
    await checkGuide(["Open Calculator", "List my windows", "Screen questions are off"],
      /Session settings|Chrome|Inspect window/);
    assert.equal(await page.locator("#launch-app").textContent(), "Open the editor");
    const tip = page.locator("[data-session-tip]");
    assert.equal(await tip.textContent(), "Open Calculator");
    await reconnect("local", {platform: "macos", live: true, limited: true, gmail_search: true});
    await checkGuide(["Open Chrome", "List my windows", "app names", "Screen questions are off",
      "Check setup → Screen Recording", "Live control in Session settings"], /Inspect window|on my screen/);
    assert.equal(await tip.textContent(), "Find the latest email from Jeff");
    await reconnect("local", {live: true, limited: true, forecasts: true});
    assert.equal(await tip.textContent(), "Open Calculator and check the weather in Austin");
    await reconnect("local", {platform: "macos", live: true, limited: true, remote: true, screen_review: true});
    await checkGuide(["Open Chrome", "app names", "What’s on my screen?", "before capture and sharing",
      "Live control in Session settings"], /Inspect window|Screen questions are off/);
    assert.deepEqual(await page.locator("#examples button:not([hidden])").allTextContents(),
      ["Open Chrome", "List my windows", "What’s on my screen?"]);
    await page.locator("#list-windows").click();
    await page.locator(".window-list").waitFor();
    assert.equal(await guide.isVisible(), false);
    assert.equal(await page.locator(".window-list button").count(), 0);
    assert.doesNotMatch(await page.locator("#steps").innerText(), /Inspect window|Move window|In window/);
    await reconnect("local", {platform: "macos", live: true, remote: true, screen_review: true});
    await checkGuide(["List my windows", "Move window one left", "Inspect window one", "What’s on my screen?",
      "before capture and sharing"], /Session settings|Screen questions are off/);
    await reconnect("local", {platform: "macos", live: true, remote: true});
    await checkGuide(["List my windows", "app names", "Inspect window one", "Screen questions are off", "Check setup → Screen Recording"],
      /Session settings|on my screen/);
    assert.equal(await page.locator("#mode").textContent(), "Live control");
    assert.doesNotMatch(await page.locator("#hint").innerText(), /Launch only|No screenshots/);
    assert.match(await page.locator("#waiting").innerText(), /List my windows/);
    send({ type: "action", status: "failed", id: 8, action: {kind: "open_app", app: "calculator"},
      detail: "Could not verify focus." });
    await page.getByText("Could not verify focus.").waitFor();
    await page.locator("#list-windows").click();
    const list = page.locator(".window-list:not(.control-list)");
    await list.getByRole("button", { name: "Inspect window 1" }).waitFor();
    assert.equal(await list.locator("i").count(), 0);
    assert.deepEqual(await list.locator("li").allTextContents(), ["<i>Slack</i>FocusedInspectMinimize", "NotesInspectMinimize"]);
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
    await approval.getByRole("button", { name: "Decline", exact: true }).click();
    await page.locator("#steps .cancelled").last().waitFor();
    assert.deepEqual(decisions, [{type: "approve", id: 12, allow: false}]);
    await page.locator("#text").fill("In window 1, find undo.");
    await page.locator("#text").press("Enter");
    await approval.getByText("Share once").waitFor();
    assert.equal(await approval.locator("i").count(), 0);
    assert.equal(await approval.locator("pre").textContent(), "find undo.\n\n1. <i>Undo</i> · button");
    assert.equal(await approval.evaluate(el => el.scrollWidth <= el.clientWidth &&
      document.documentElement.scrollWidth <= innerWidth), true);
    await approval.getByRole("button", { name: "Share once", exact: true }).click();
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
    await page.locator("#list-windows").click();
    await list.getByRole("button", { name: "Minimize window 2" }).click();
    await page.locator("#steps .done").getByText("Minimize window 2", { exact: true }).waitFor();
    assert.equal(await list.locator("button").count(), 0);
    for (const [id, mode, label] of [
      [20, "open", "Open Chrome"], [21, "new_window", "Open a new Chrome window"],
      [22, "pair", "Open two new Chrome windows side by side"]
    ]) {
      send({ type: "action", status: "done", id, action: { kind: "chrome", mode } });
      await page.locator("#steps").getByText(label, { exact: true }).waitFor();
    }
    async function submit(text) {
      await page.locator("#text").fill(text);
      await page.locator("#text").press("Enter");
    }
    await submit("Open the file on the top right of my desktop");
    await approval.getByText("Open once").waitFor();
    assert.match(await approval.innerText(), /top right of the desktop/);
    assert.match(await approval.innerText(), /<i>Demo<\/i>\.txt/);
    assert.equal(await approval.locator("i").count(), 0);
    await approval.getByText("Open once").click();
    await page.locator("#steps .done").filter({ hasText: "top right of the desktop" }).waitFor();
    assert.deepEqual(decisions.slice(3), [{ type: "approve", id: file.id, allow: true }]);

    // The two actions share a turn, but only the Gmail search awaits consent.
    const beforeMail = decisions.slice();
    const openSearch = approval.getByRole("button", { name: "Open search once", exact: true });
    async function checkSearch() {
      await approval.getByText(mailTitle + "?", { exact: true }).waitFor();
      assert.match(await approval.innerText(), /mail\.google\.com in Chrome/);
      assert.equal(await approval.locator("pre").textContent(), "From: Jeff");
      assert.equal(await openSearch.isEnabled(), true);
      assert.doesNotMatch(await page.locator("#steps").textContent(), /Jeff/);
    }
    async function requestSearch(id) {
      mail = { type: "action", id, status: "approval", early: false,
        action: { kind: "gmail_search", text: "From: Jeff" },
        detail: "Open mail.google.com in Chrome using its first signed-in Google account." };
      await submit(mailPrompt);
      await checkSearch();
      await openSearch.evaluate(button => { window.oldSearch = button; });
    }
    async function clearedSearch() {
      await approval.waitFor({ state: "hidden" });
      assert.equal(await approval.locator("pre").count(), 0);
      assert.doesNotMatch(await page.locator("#steps").textContent(), /Jeff/);
      // Even a retained DOM reference must not authorize an expired action.
      await page.evaluate(() => window.oldSearch.click());
    }
    await requestSearch(23);
    const forecast = { type: "action", id: 24, early: false, action: { kind: "forecast" } };
    send({ ...forecast, status: "running" });
    await page.locator("#steps .running").getByText("Check the forecast").waitFor();
    assert.deepEqual(await activity(), ["off", "0", "0", "1", "0", "1", "0"],
      "Only status flags cross the native bridge during simultaneous approval and tools");
    assert.equal(await page.locator("#status").textContent(), "Review action");
    assert.equal(await page.locator("#tools-state").textContent(), "Running");
    assert.equal(await page.locator("#steps .running code").textContent(), "forecast");
    send({ ...forecast, status: "done" });
    const answer = "Synthetic weekend forecast for Austin: sunny.";
    send({ type: "reply", text: answer, final: true });
    await page.locator("#messages .assistant").getByText(answer, { exact: true }).waitFor();
    await page.locator("#steps .done").getByText("Check the forecast").waitFor();
    assert.deepEqual(await activity(), ["off", "0", "0", "0", "0", "1", "0"]);
    assert.equal(await page.locator("#tools-state").textContent(), "Review");
    await checkSearch();
    assert.deepEqual(decisions, beforeMail);
    await openSearch.click();
    await page.locator("#steps .done").getByText(mailTitle, { exact: true }).waitFor();
    assert.deepEqual(await activity(), ["off", "0", "0", "0", "0", "0", "0"]);
    await clearedSearch();
    await requestSearch(25);
    const expectedMail = [...beforeMail, { type: "approve", id: 23, allow: true }];
    assert.deepEqual(decisions, expectedMail);
    await page.locator("#stop").click();
    await clearedSearch();
    await requestSearch(26);
    assert.equal(await page.locator("#steps .cancelled").getByText(mailTitle, { exact: true }).count(), 1);
    assert.deepEqual(decisions, expectedMail);
    await submit("Please open Calculator");
    await page.locator("#messages .user").getByText("Please open Calculator", { exact: true }).waitFor();
    await clearedSearch();
    // Ordered socket round trip after the stale click, without a timing delay.
    await submit("Open the calculator please");
    await page.locator("#messages .user").getByText("Open the calculator please", { exact: true }).waitFor();
    assert.equal(await page.locator("#steps .cancelled").getByText(mailTitle, { exact: true }).count(), 2);
    assert.deepEqual(decisions, expectedMail);

    const vision = "Qwen3-VL-4B-Instruct Q4_K_M";
    const privatePipeline = {
      transcription: "Prime GPU · Whisper small.en", planner: "Prime GPU · Qwen3-1.7B Q8_0",
      vision: "Private Prime GPU · " + vision, voice: "Prime GPU · Piper LJSpeech medium",
      background: "Prime GPU · Qwen3-1.7B Q8_0"
    };
    await reconnect("qwen", { platform: "macos", live: true, remote: true,
      screen_review: true, visual_buttons: true, pipeline: privatePipeline });
    await page.locator("#dismiss").click();
    for (const viewport of [{ width: 1080, height: 780 }, { width: 375, height: 667 }]) {
      await page.setViewportSize(viewport);
      await badge.click();
      assert.deepEqual(await details.locator("dt").allTextContents(),
        ["Transcription", "Planner", "Vision", "Desktop actions", "Voice replies", "Background tasks"]);
      assert.deepEqual(await details.locator("dd").allTextContents(), [
        privatePipeline.transcription, privatePipeline.planner, privatePipeline.vision,
        "Local Rust rules and intent classifier", privatePipeline.voice + " · Off", privatePipeline.background
      ]);
      assert.match(await details.innerText(), /sharing it with the vision model/);
      assert.equal(await details.evaluate(panel => {
        const box = panel.getBoundingClientRect();
        if (panel.scrollWidth > panel.clientWidth || document.documentElement.scrollWidth > innerWidth) return false;
        return [...panel.querySelectorAll("dt, dd")].every(row => {
          panel.scrollTop += row.getBoundingClientRect().top - box.top;
          const r = row.getBoundingClientRect();
          return r.height > 0 && r.top >= box.top - 1 && r.bottom <= box.bottom + 1;
        });
      }), true, "Every model and role should fit the scrollable details region");
      await badge.click();
    }

    // Entirely synthetic. The reviewed image never enters a screenshot, log,
    // network request or assertion message, even when the test fails.
    const frame = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = 1200;
      canvas.height = 700;
      return canvas.toDataURL("image/jpeg");
    });
    const approved = decisions.slice();
    let sequence = 30;
    async function ask(detail = "Send once to Test Vision. AI voice may use the speech provider.", action = look) {
      capture = { type: "action", id: sequence++, status: "approval", action, detail: "Local capture only." };
      review = { ...capture, id: sequence++, frame, detail };
      await submit(action.question);
      await approval.getByText("Capture once").waitFor();
      assert.match(await approval.innerText(), /primary display locally/);
      assert.equal(await approval.locator("img").count(), 0);
      assert.equal(await approval.getByText("Share once").count(), 0);
      assert.deepEqual(decisions, approved);
    }
    async function captureOnce() {
      await approval.getByText("Capture once").click();
      approved.push({ type: "approve", id: capture.id, allow: true });
    }
    async function openReview(detail, action = look) {
      await ask(detail, action);
      await captureOnce();
      await approval.locator("button:enabled").filter({ hasText: "Share once" }).waitFor();
      assert.deepEqual(decisions, approved);
      assert.equal(await approval.locator("p").textContent(), review.detail);
      assert.equal(await approval.locator("pre").textContent(), action.question);
      assert.equal(await page.evaluate(() => {
        const image = document.querySelector("#approval img");
        window.oldImage = image;
        window.oldShare = document.querySelector("#approval button:last-child");
        return image.naturalWidth === 1200 && document.images.length === 1 &&
          !document.querySelector(".workspace").outerHTML.includes("data:image/");
      }), true);
    }
    async function cleared() {
      await approval.waitFor({ state: "hidden" });
      assert.equal(await page.evaluate(() => {
        window.oldShare?.click();
        return !window.oldImage?.hasAttribute("src") && !document.images.length &&
          !document.body.outerHTML.includes("data:image/") &&
          !JSON.stringify([localStorage, sessionStorage, history.state]).includes("data:image/");
      }), true);
      assert.deepEqual(decisions, approved);
    }
    await ask();
    await approval.getByRole("button", { name: "Decline", exact: true }).click();
    approved.push({ type: "approve", id: capture.id, allow: false });
    await page.locator("#steps .cancelled").filter({ hasText: "Capture primary display locally" }).waitFor();
    await cleared();
    await openReview("Share this image and your question once with " + vision +
      " on a private Prime GPU via the gateway at 127.0.0.1? If AI voice is on, the answer may also go to the speech provider.");
    assert.equal(await approval.locator("p").evaluate(p => p.scrollHeight <= p.clientHeight + 1 &&
      p.scrollWidth <= p.clientWidth && document.documentElement.scrollWidth <= innerWidth), true);
    assert.equal(await page.evaluate(() => [...document.querySelectorAll("#stop, #approval button, #screen-review")].every(el => {
      const r = el.getBoundingClientRect();
      return r.top >= 0 && r.bottom <= innerHeight && el.contains(document.elementFromPoint(r.x + r.width / 2, r.y + r.height / 2));
    })), true, "Stop, image and review controls should remain visible on the narrow panel");
    await approval.getByText("Expand preview").click();
    assert.equal(await approval.locator("figure").evaluate(el => el.scrollWidth > el.clientWidth &&
      document.documentElement.scrollWidth <= innerWidth), true);
    await approval.getByText("Fit preview").click();
    await approval.getByRole("button", { name: "Decline", exact: true }).click();
    approved.push({ type: "approve", id: review.id, allow: false });
    await page.locator("#steps .cancelled").filter({ hasText: "Share screenshot and question" }).waitFor();
    await page.locator("#steps .done").filter({ hasText: "Capture primary display locally" }).waitFor();
    await cleared();
    await openReview();
    await approval.getByRole("button", { name: "Share once", exact: true }).click();
    approved.push({ type: "approve", id: review.id, allow: true });
    await page.locator("#steps li:last-child.done").waitFor();
    await cleared();
    await openReview();
    await page.locator("#stop").click();
    send(review);
    await cleared();
    await ask();
    review.id = capture.id;
    await captureOnce();
    approved.push({ type: "approve", id: review.id, allow: false });
    await page.locator("#notice").filter({ hasText: "Screenshot review unavailable" }).waitFor();
    await page.locator("#steps li:last-child.cancelled").waitFor();
    await cleared();
    await ask();
    review.frame = "https://example.invalid/never-request";
    await captureOnce();
    approved.push({ type: "approve", id: review.id, allow: false });
    await page.locator("#steps li:last-child.cancelled").waitFor();
    await cleared();
    await ask();
    review.action = { ...look, question: "A different question?" };
    await captureOnce();
    approved.push({ type: "approve", id: review.id, allow: false });
    await page.locator("#steps li:last-child.cancelled").waitFor();
    await cleared();
    await ask();
    review.frame = "data:image/jpeg;base64,/9j/AQID/9k=";
    await captureOnce();
    await approval.getByText(/Can’t display this image/).waitFor();
    assert.equal(await approval.getByText("Share once").isDisabled(), true);
    await approval.getByRole("button", { name: "Decline", exact: true }).click();
    approved.push({ type: "approve", id: review.id, allow: false });
    await page.locator("#steps li:last-child.cancelled").waitFor();
    await cleared();
    await ask();
    review.remaining_ms = 0;
    await captureOnce();
    await page.locator("#notice").filter({ hasText: "Review expired" }).waitFor();
    await cleared();
    await openReview();
    // Dropping the frame on a repeated review must not turn Capture once
    // into a way to share without the user seeing the image.
    send({ ...review, frame: undefined });
    approved.push({ type: "approve", id: review.id, allow: false });
    await page.locator("#notice").filter({ hasText: "Screenshot review unavailable" }).waitFor();
    await page.locator("#steps li:last-child.cancelled small").filter({ hasText: "Cancelled" }).waitFor();
    await cleared();
    await openReview();
    send({ type: "action", id: review.id, action: look, status: "cancelled" });
    await cleared();
    // A visual press is separate from both local capture and disclosure.
    // Keep the label transient and never reuse a share click as a press.
    for (const allow of [false, true]) {
      await openReview("Share once with Qwen3-VL on the private GPU to locate a button.", point);
      visualPress = { type: "action", id: sequence++, status: "approval", action: { kind: "press_visual" },
        detail: "Workshop clock · button “<i>Start timer</i>”", remaining_ms: 30000 };
      await approval.getByRole("button", { name: "Share once", exact: true }).click();
      approved.push({ type: "approve", id: review.id, allow: true });
      const pressOnce = approval.getByText("Press once", { exact: true });
      await pressOnce.waitFor();
      assert.ok((await approval.innerText()).includes(visualPress.detail));
      assert.equal(await approval.locator("img,i").count(), 0);
      assert.equal(await page.locator("#steps").getByText(/Start timer/).count(), 0);
      await pressOnce.dispatchEvent("click", { detail: 2 });
      await page.evaluate(() => window.oldShare.click());
      assert.deepEqual(decisions, approved);
      await (allow ? pressOnce : approval.getByText("Decline")).click();
      approved.push({ type: "approve", id: visualPress.id, allow });
      await page.locator("#steps li:last-child." + (allow ? "done" : "cancelled")).waitFor();
      await cleared();
      assert.equal(await page.locator("#steps").getByText(/Start timer/).count(), 0);
    }
    send(visualPress);
    approved.push({ type: "approve", id: visualPress.id, allow: false });
    await page.locator("#steps li:last-child.cancelled").waitFor();
    await cleared();
    await openReview();
    await reconnect("local");
    assert.equal(await page.locator("#mode").textContent(), "Preview only");
    await cleared();
    assert.equal(await page.locator("#list-windows").isVisible(), false);
    send(listing);
    send(found);
    await page.getByText("List visible windows").waitFor();
    assert.equal(await list.count(), 0);
    assert.equal(await buttons.count(), 0);
    assert.deepEqual(decisions, approved);
    assert.equal(await page.evaluate(() => window.captureAttempts), 0);
    assert.deepEqual(errors, []);
    console.log("Chromium model details, launch-only, screenshot consent, desktop file review, Gmail approval with forecast, narrow layout and reconnect passed.");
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
