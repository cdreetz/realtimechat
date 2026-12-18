// Real preview helper and Chromium. Only the private task gateway is simulated.
const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } = require("node:fs");
const { createServer } = require("node:http");
const { tmpdir } = require("node:os");
const { join } = require("node:path");
const { createInterface } = require("node:readline");
const { chromium } = require("playwright-core");

async function test() {
  const state = mkdtempSync(join(tmpdir(), "realtime-server-tasks-"));
  const key = "isolated-test-credentials", local = "private-local-objective";
  const failure = "private-gateway-diagnostic", errors = [], writes = [], commands = [];
  const old = { id: 7, objective: "Existing server task", status: "done",
    output: "Checked <b>result</b>", updated_ms: 1 };
  // An existing local queue must remain private and completely untouched.
  const saved = JSON.stringify({ destination: "remote-explicit-retry-v1", last: 7,
    items: [{ ...old, objective: local }] });
  writeFileSync(join(state, "tasks.json"), saved, { mode: 0o600 });
  function privateState() {
    assert.deepEqual(readdirSync(state), ["tasks.json"]);
    assert.equal(readFileSync(join(state, "tasks.json"), "utf8"), saved);
  }

  const tag = n => n.toString(16).padStart(32, "0");
  const objective = "Draft a summary";
  const expected = [
    { revision: tag(1), request: { op: "submit", objective } },
    { revision: tag(3), request: { op: "cancel", id: 8 } },
    { revision: tag(4), request: { op: "forget", id: 8 } }
  ];
  let online = false, version = 1, items = [old], outages = 0;
  const gateway = createServer(async (req, res) => {
    try {
      assert.equal(req.url, "/v1/tasks");
      assert.ok(req.headers.authorization === "Bearer " + key, "Missing task authorization");
      if (req.method === "GET") {
        if (!online) {
          ++outages;
          res.writeHead(503).end(failure);
          return;
        }
        if (req.headers["if-none-match"] === '"' + tag(version) + '"') {
          res.writeHead(304).end();
          return;
        }
      } else {
        assert.equal(req.method, "POST");
        let raw = "";
        for await (const bytes of req) raw += bytes;
        assert.ok(!raw.includes(local), "Local data reached gateway");
        const change = JSON.parse(raw);
        assert.ok(online, "Mutation while offline");
        assert.deepEqual(change, expected[writes.length]);
        assert.equal(change.revision, tag(version));
        writes.push(change);
        if (change.request.op === "submit") {
          items.push({ id: 8, objective, status: "running", output: "", updated_ms: 2 });
        } else if (change.request.op === "cancel") {
          items[1].status = "cancelled";
        } else {
          items = [old];
        }
        ++version;
      }
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ instance: "c".repeat(32), revision: tag(version), items }));
    } catch (error) {
      errors.push(error.message);
      res.writeHead(500).end();
    }
  });
  gateway.on("upgrade", (_req, socket) => {
    errors.push("Unexpected speech connection");
    socket.destroy();
  });
  gateway.listen(0, "127.0.0.1");
  await once(gateway, "listening");
  let browser, child, stderr = "";
  try {
    browser = await chromium.launch({
      executablePath: process.env.CHROMIUM_PATH || "/usr/bin/chromium", args: ["--no-sandbox"]
    });
    child = spawn(process.argv[2] || "target/release/realtime-desktop", ["--launcher"], {
      env: { HOME: state, PATH: process.env.PATH, RT_STATE_DIR: state,
        RT_REMOTE_BASE_URL: "http://127.0.0.1:" + gateway.address().port + "/v1",
        RT_REMOTE_API_KEY: key, RT_REMOTE_MODEL: "fixture", RT_REMOTE_TASKS: "server" },
      stdio: ["pipe", "pipe", "pipe"]
    });
    child.stderr.on("data", bytes => { stderr += bytes; });
    const [url] = await Promise.race([
      once(createInterface({ input: child.stdout }), "line"),
      once(child, "exit").then(() => { throw Error("Helper startup failed"); }),
      new Promise((_, reject) => setTimeout(() => reject(Error("Helper timeout")), 8000).unref())
    ]);
    const origin = new URL(url).origin;
    assert.equal(new URL(origin).hostname, "127.0.0.1");
    const page = await browser.newPage({ serviceWorkers: "block" });
    page.setDefaultTimeout(10000);
    page.on("pageerror", error => errors.push(error.message));
    await page.addInitScript(() => {
      navigator.mediaDevices.getUserMedia = async () => { throw Error("No microphone in test"); };
    });
    await page.route("**/*", route => {
      if (new URL(route.request().url()).origin === origin) return route.continue();
      errors.push("Browser attempted to bypass private helper");
      return route.abort();
    });
    page.on("websocket", socket => {
      socket.on("framereceived", ({ payload }) => {
        if ([local, key, failure].some(secret => payload.includes(secret))) errors.push("Private data in UI");
      });
      socket.on("framesent", ({ payload }) => {
        if (typeof payload !== "string") return errors.push("Unexpected audio frame");
        const message = JSON.parse(payload);
        if (message.type === "task") commands.push(message);
      });
    });
    await page.goto(url);
    await page.locator("#connection.online").waitFor();
    await page.locator("#task-toggle").click();
    await page.locator("#task-location").filter({ hasText: /server/i }).waitFor();
    const status = page.locator("#task-status");
    async function offline() {
      await status.filter({ hasText: /disconnected/i }).waitFor();
      await page.locator("#objective:disabled").waitFor();
      assert.equal(await page.locator("#task-form button").isDisabled(), true);
      assert.equal(await page.locator("#connection.online").isVisible(), true);
      assert.equal(await page.locator("#stop").isEnabled(), true);
      privateState();
    }
    await offline();
    assert.equal(writes.length, 0);
    online = true;
    const row = name => page.locator("#task-list details").filter({ hasText: name });
    const previous = row(old.objective);
    await previous.locator("summary").click();
    assert.equal(await previous.locator("p").textContent(), old.output);
    assert.equal(await previous.locator("b").count(), 0);
    await page.locator("#objective").fill(objective);
    await page.locator("#task-form button").click();
    const current = row(objective);
    await current.locator("summary").filter({ hasText: "running" }).click();
    // Drop the service with a visible running task. A fresh revision on
    // recovery is required even when this item's ID and state are unchanged.
    online = false;
    await offline();
    assert.equal(writes.length, 1);
    assert.equal(await current.locator("button:enabled").count(), 0);
    ++version;
    online = true;
    await page.locator("#objective:enabled").waitFor();
    assert.equal(await status.isVisible(), false);
    if (await current.getAttribute("open") === null) await current.locator("summary").click();
    await current.getByRole("button", { name: "Cancel" }).click();
    await current.locator("summary").filter({ hasText: "cancelled" }).waitFor();
    await current.getByRole("button", { name: "Forget" }).click();
    assert.equal(writes.length, 2);
    await current.getByRole("button", { name: "Confirm removal" }).click();
    await current.waitFor({ state: "detached" });
    assert.equal(await previous.count(), 1);
    assert.ok(outages >= 2);
    assert.deepEqual(writes, expected);
    assert.deepEqual(commands, expected.map(({ request, revision }) =>
      ({ type: "task", ...request, revision })));
    assert.deepEqual(errors, []);
    privateState();
  } finally {
    await browser?.close();
    if (child && child.exitCode === null && child.signalCode === null && child.pid) {
      const exit = once(child, "exit");
      child.stdin.end();
      const deadline = setTimeout(() => child.kill(), 5000);
      await exit;
      clearTimeout(deadline);
    }
    gateway.closeAllConnections();
    gateway.close();
    try {
      privateState();
      assert.ok(![key, failure, local].some(secret => stderr.includes(secret)));
    } finally {
      rmSync(state, { recursive: true, force: true });
    }
  }
  console.log("Chromium server tasks, offline recovery, revision checks and local queue privacy passed");
}

test().catch(error => {
  console.error(error.message.replace(/#token=[^\s'"]+/g, "#token=…"));
  process.exitCode = 1;
});
