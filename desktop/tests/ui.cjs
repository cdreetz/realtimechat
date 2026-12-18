// Run against an API-free preview server, with its tokenized URL as argv[2].
const { chromium } = require("playwright-core");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { join } = require("node:path");

async function test(url) {
  const browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_PATH || "/usr/bin/chromium",
    args: ["--no-sandbox", "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
      "--autoplay-policy=no-user-gesture-required"]
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1280, height: 840 } });
    page.setDefaultTimeout(6000);
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    try {
      await page.goto(url, { waitUntil: "domcontentloaded" });
      await page.locator("#connection.online").waitFor();
      assert.equal(new URL(page.url()).hash, "");
      assert.equal(await page.locator("#mode").innerText().then(s => s.toLowerCase()), "preview only");
      assert.equal(await page.locator("#status").innerText(), "Keyboard mode");
      // Exercise the exact silent probe from the launcher against the shipped
      // assets and CSP. Native WebKit still has its own acceptance gate.
      const swift = readFileSync(join(__dirname, "../packaging/macos/main.swift"), "utf8");
      const script = swift.match(/let check = """([\s\S]+?)"""/);
      assert.ok(script, "missing native WebKit smoke probe");
      assert.equal(await page.evaluate("(async () => {" + script[1] + "})()"), true,
        "silent Worklet delivery or acknowledgement failed");
      await page.screenshot({ path: "/tmp/ui-home.png" });

      const text = page.locator("#text");
      await page.locator("#examples button").nth(1).click();
      assert.ok((await text.inputValue()).includes("editor"));
      assert.equal(await page.locator("#messages article").count(), 0);
      await page.locator("#stream").check();
      await text.fill("Open the editor on the left");
      await page.locator("#messages .user.partial").waitFor();
      await text.fill("Open the editor on the left and open Calculator");
      await page.locator("#steps li.done").filter({ hasText: "Early" }).first().waitFor();
      assert.ok(await text.inputValue(), "early action must precede Enter");
      await text.press("Enter");
      await page.locator("#steps li.done").nth(2).waitFor();
      await page.locator("#messages .assistant:not(.partial)").first().waitFor();
      assert.equal(await page.locator("#steps li").count(), 3, "no duplicate actions");
      await page.locator("#stream").uncheck();

      const input = "Type in editor <b>Literal text</b>";
      await text.fill(input);
      await page.locator("#send").click();
      await page.locator("#approval").waitFor();
      assert.equal(await page.locator("#approval pre").textContent(), "<b>Literal text</b>");
      assert.equal(await page.locator("#approval b").count(), 0);
      await page.screenshot({ path: "/tmp/ui-review.png" });
      await page.getByRole("button", { name: "Decline" }).click();
      await page.locator("#steps li.failed, #steps li.cancelled").first().waitFor();
      await text.fill("Type in editor Approved");
      await text.press("Enter");
      await page.getByRole("button", { name: "Allow once" }).click();
      await page.locator("#steps li.done").filter({ hasText: "Type in Editor" }).waitFor();
      await page.locator("#approval").waitFor({ state: "hidden" });
      await page.screenshot({ path: "/tmp/ui-session.png" });

      await page.locator("#stream").check();
      await text.fill("Open Notes");
      await page.locator("#messages .user.partial").waitFor();
      await text.press("Escape");
      await page.locator("#messages .user.partial").waitFor({ state: "hidden" });
      assert.equal(await page.locator("#steps li").count(), 5);
      await page.setViewportSize({ width: 390, height: 820 });
      await page.screenshot({ path: "/tmp/ui-compact.png" });
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth > innerWidth), false);

      // Exercise actual capture and Web Audio graph using Chromium's fake
      // microphone only. The resulting bytes are never sent to any service.
      const capture = await page.evaluate(async () => {
        const { SessionAudio } = await import("/audio.js");
        let audio;
        try {
          return await new Promise((resolve, reject) => {
            const watchdog = setTimeout(() => reject(new Error("Mic worklet produced no audio")), 5000);
            audio = new SessionAudio({
              frame({ pcm }) { clearTimeout(watchdog); resolve(pcm.byteLength); },
              micError: reject, playing() {}
            });
            audio.startMic().catch(reject);
          });
        } finally { audio.close(); }
      });
      assert.equal(capture, 960);
      assert.deepEqual(errors, []);
      console.log("UI preview, streaming commands, deduplication, approval, decline, Escape, narrow layout and 24 kHz mic capture passed.");
    } catch (error) {
      await page.screenshot({ path: "/tmp/ui-failure.png" }).catch(() => {});
      console.error("UI state", await page.locator("body").innerText().catch(() => ""), errors);
      throw error;
    }
  } finally {
    await browser.close();
  }
}
test(process.argv[2]).catch(error => {
  console.error(error.message.replace(/#token=[^\s'"]+/g, "#token=…"));
  process.exitCode = 1;
});
