// Run from desktop with the Rust release binary and Chromium. The transport,
// worker queue and browser are real. A loopback fixture supplies model output.
const assert = require("node:assert/strict");
const { chromium } = require("playwright-core");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const { mkdtempSync, rmSync } = require("node:fs");
const { createServer } = require("node:http");
const { tmpdir } = require("node:os");
const { join } = require("node:path");
const { createInterface } = require("node:readline");

async function test() {
  const state = mkdtempSync(join(tmpdir(), "realtime-ui-"));
  let hold;
  let began;
  let modelCalls = 0, leakedLabel = false;
  const firstCall = new Promise(resolve => { began = resolve; });
  const model = createServer(async (req, res) => {
    modelCalls++;
    let body = "";
    for await (const bytes of req) body += bytes;
    if (/\bseven\b/i.test(body)) leakedLabel = true;
    const request = JSON.parse(body);
    assert.equal(req.headers.authorization, undefined);
    if (!request.stream) {
      assert.equal(request.tools, undefined);
      if (!hold) {
        hold = res;
        began();
        return;
      }
      const content = request.messages.length > 2 ? "Checked <i>result</i>" : "Draft";
      res.setHeader("Content-Type", "application/json");
      res.end(JSON.stringify({ choices: [{ message: { content }, finish_reason: "stop" }] }));
      return;
    }
    const call = { index: 0, function: { name: "inspect_ui", arguments: '{"app":"calculator"}' } };
    const choice = { delta: { tool_calls: [call] }, finish_reason: "tool_calls" };
    res.setHeader("Content-Type", "text/event-stream");
    res.end("data: " + JSON.stringify({ choices: [choice] }) + "\n\ndata: [DONE]\n\n");
  });
  model.listen(0, "127.0.0.1");
  await once(model, "listening");
  const child = spawn(process.argv[2] || "target/release/realtime-desktop", ["--launcher"], {
    env: { HOME: state, PATH: process.env.PATH, RT_STATE_DIR: state,
      RT_CHAT_BASE_URL: "http://127.0.0.1:" + model.address().port + "/v1", RT_CHAT_MODEL: "fixture" },
    stdio: ["pipe", "pipe", "inherit"]
  });
  let browser;
  try {
    const stdout = createInterface({ input: child.stdout });
    const [url] = await Promise.race([
      once(stdout, "line"), once(child, "exit").then(() => { throw Error("server startup failed"); })
    ]);
    // Exercise the native endpoint independently of the page's Stop button.
    const link = new URL(url);
    const token = new URLSearchParams(link.hash.slice(1)).get("token");
    async function nativeStop() {
      const response = await fetch(new URL("/stop", link.origin), {
        method: "POST", headers: { Authorization: "Bearer " + token },
        signal: AbortSignal.timeout(2500), redirect: "error"
      });
      assert.equal(response.status, 204, "controller failed to acknowledge native Stop");
    }
    browser = await chromium.launch({
      executablePath: process.env.CHROMIUM_PATH || "/usr/bin/chromium",
      args: ["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream"]
    });
    const errors = [];
    const page = await browser.newPage();
    const actions = [], decisions = [];
    let live;
    page.on("websocket", socket => {
      socket.on("framereceived", ({ payload }) => {
        if (typeof payload !== "string") return;
        const event = JSON.parse(payload);
        if (event.type === "ready") live = event.live;
        if (event.type === "action") actions.push(event);
      });
      socket.on("framesent", ({ payload }) => {
        if (typeof payload !== "string") return;
        const event = JSON.parse(payload);
        if (event.type === "approve") decisions.push(event);
      });
    });
    page.on("pageerror", error => errors.push(error.message));
    page.setDefaultTimeout(6000);
    await page.goto(url);
    await page.locator("#connection.online").waitFor();
    await page.locator("#model-toggle").click();
    await page.getByRole("region", { name: "Configured models" }).waitFor();
    assert.deepEqual(await page.locator("#pipeline dd[id]").allTextContents(), [
      "Not configured", "Custom endpoint · fixture", "Not configured", "Custom endpoint · fixture"
    ]);
    await page.locator("#model-toggle").click();
    assert.equal(modelCalls, 0, "Checking model settings must not issue a model request");
    const other = await browser.newPage();
    other.setDefaultTimeout(6000);
    await other.goto(url);
    await other.locator("#reconnect").waitFor();
    assert.match(await other.locator("#notice").textContent(), /already controlling/);

    await page.locator("#task-toggle").click();
    await page.locator("#objective").fill("Write a short summary");
    await page.locator("#task-form button").click();
    const row = page.locator("#task-list details");
    await row.locator("summary").filter({ hasText: "running" }).click();
    await Promise.race([firstCall, new Promise((_, reject) => {
      setTimeout(() => reject(Error("worker did not start")), 6000).unref();
    })]);
    await page.locator("#stop").click();
    await nativeStop();
    assert.match(await row.innerText(), /running/i);
    await row.getByRole("button", { name: "Cancel" }).click();
    await row.getByRole("button", { name: "Retry" }).click();
    await row.locator("summary").filter({ hasText: "done" }).waitFor();
    assert.equal(await row.locator("p").textContent(), "Checked <i>result</i>");
    assert.equal(await row.locator("i").count(), 0);
    await page.locator("#close-tasks").click();

    const text = page.locator("#text");
    const review = page.locator("#approval");
    const allow = review.getByRole("button", { name: "Allow once" });
    const lastReply = page.locator("#messages .assistant:last-child:not(.partial)");
    const before = modelCalls;
    assert.equal(live, false);
    async function requestPress() {
      await text.fill("Press the seven button in Calculator.");
      await text.press("Enter");
      await review.waitFor();
      assert.match(await review.locator("strong").innerText(), /activate.*calculator/i);
      const detail = await review.innerText();
      assert.match(detail, /\bseven\b/);
      assert.match(detail, /\bbutton\b/i);
      assert.match(detail, /\bpreview\b/i);
      assert.equal(modelCalls, before);
    }

    await requestPress();
    await review.getByRole("button", { name: "Decline" }).click();
    await lastReply.filter({ hasText: /declined/i }).waitFor();
    await page.locator("#steps li.cancelled:last-child").waitFor();
    await requestPress();
    const stale = await allow.elementHandle();
    await nativeStop();
    await review.waitFor({ state: "hidden" });
    await requestPress();
    // Even an identical new request must not revive an old consent button.
    await stale.evaluate(button => button.click());
    await stale.dispose();
    assert.equal(await review.isVisible(), true);
    await allow.click();
    await lastReply.filter({ hasText: /preview/i }).waitFor();
    await page.locator("#steps li.done:last-child small").filter({ hasText: /preview/i }).waitFor();
    assert.equal(modelCalls, before);
    assert.deepEqual(actions.map(event => event.status),
      ["approval", "cancelled", "approval", "cancelled", "approval", "running", "done"]);
    for (const event of actions) {
      assert.deepEqual(event.action, { kind: "activate_control", app: "calculator" });
      assert.equal(event.early, false);
    }
    const [declined, stopped, allowed] = actions.filter(event => event.status === "approval").map(event => event.id);
    assert.equal(new Set([declined, stopped, allowed]).size, 3);
    assert.deepEqual(actions.map(event => event.id), [declined, declined, stopped, stopped, allowed, allowed, allowed]);
    assert.deepEqual(decisions, [
      { type: "approve", id: declined, allow: false },
      { type: "approve", id: allowed, allow: true }
    ]);

    // A subsequent genuine inspection still uses the planner, without the
    // privately requested control appearing in conversation history.
    await text.fill("Inspect the calculator controls for me");
    await text.press("Enter");
    await page.locator("#approval").waitFor();
    assert.match(await page.locator("#approval").textContent(), /Calculator/);
    assert.match(await page.locator("#approval").textContent(), /planner/);
    assert.equal(modelCalls, before + 1);
    assert.equal(leakedLabel, false);
    await page.getByRole("button", { name: "Decline" }).click();
    await page.locator("#steps li.cancelled:last-child").waitFor();
    await text.fill("Type in editor Stopped");
    await text.press("Enter");
    await page.locator("#approval").waitFor();
    await nativeStop();
    assert.equal(await page.locator("#approval").isVisible(), false);
    assert.equal(await page.locator("#steps li.done").count(), 1);
    await text.fill("Type in editor Draft");
    await text.press("Enter");
    await page.getByRole("button", { name: "Edit", exact: true }).click();
    assert.equal(await text.inputValue(), "Type in editor Draft");
    await text.fill("Type in editor Revised");
    await text.press("Enter");
    await page.locator("#approval pre").filter({ hasText: "Revised" }).waitFor();
    await page.getByRole("button", { name: "Allow once" }).click();
    await page.locator("#steps li.done:last-child").waitFor();
    await lastReply.filter({ hasText: /preview/i }).waitFor();
    assert.equal(await page.locator("#steps li.done").count(), 2);
    await page.close();
    await other.locator("#reconnect").click();
    await other.locator("#connection.online").waitFor();
    await other.locator("#task-toggle").click();
    await other.locator("#task-list summary").filter({ hasText: "done" }).click();
    await other.getByRole("button", { name: "Forget" }).click();
    await other.getByRole("button", { name: "Confirm removal" }).click();
    await other.locator("#task-list details").waitFor({ state: "detached" });
    assert.deepEqual(errors, []);
    console.log("Chromium native Stop, task cancellation, retry, persistence, forget, private activation, stale consent, inspect consent, dictation edit and reconnect passed");
    await require("./ui-speech.cjs")(browser, url);
    await require("./ui-inference.cjs")(browser, url);
  } finally {
    await browser?.close();
    child.stdin.end();
    if (child.exitCode == null) {
      const deadline = setTimeout(() => child.kill(), 5000);
      await once(child, "exit");
      clearTimeout(deadline);
    }
    model.closeAllConnections();
    model.close();
    rmSync(state, { recursive: true, force: true });
  }
}

test().catch(error => {
  console.error(error.message.replace(/#token=[^\s'"]+/g, "#token=…"));
  process.exitCode = 1;
});
