"""Prime regression for the covered window / split layout session. Synthetic desktop only."""
import json
import os
from pathlib import Path
import traceback

from playwright.sync_api import expect, sync_playwright

from controls_check import BASE, CONTROLS
from points_check import event, select_model

# The Mac bridge is mocked at fetch(), below the real permission, image,
# wire encoding and reply-correlation paths. A blind click never moves a window.
DESKTOP = CONTROLS + """
const windows = [
  {window_id:31,app:"Google Chrome",title:"Realtime · Voice lab",x:20,y:30,width:900,height:925},
  {window_id:77,app:"Codex",title:"realtime swarm",x:70,y:90,width:670,height:700}
];
fixture.windows = windows;
fixture.layout = false;
function paint() {
  const ctx = fixture.canvas.getContext("2d");
  ctx.fillStyle = "#23486a";
  ctx.fillRect(0,0,1280,720);
  for (const w of windows.slice().reverse()) {
    const x = w.x*1.28, y = w.y*.72;
    ctx.fillStyle = w.window_id === 77 ? "#222c38" : "#18332b";
    ctx.fillRect(x,y,w.width*1.28,w.height*.72);
    ctx.fillStyle = "white";
    ctx.font = "bold 19px sans-serif";
    ctx.fillText(w.app + "    " + w.title, x+20, y+30);
  }
}
const mac = window.fetch;
window.fetch = async (url, init) => {
  if (!String(url).startsWith("http://127.0.0.1:49991/action")) return mac(url,init);
  const [secret, stamp, line] = init.body.split(" ");
  if (secret !== "b".repeat(64) || !/^\\d{16}$/.test(stamp)) throw Error("bad envelope");
  const reply = status => new Response(status,{headers:{"X-Voice-Lab-Helper":"VoiceLabControls",
     "X-Voice-Lab-Protocol":fixture.oldHelper ? "1" : "2"}});
  if (line === "capabilities") return reply(fixture.oldHelper ? "controls_update_required" : "ready");
  if (line === "authorize_windows" && fixture.oldHelper) return reply("invalid_arguments");
  if (line === "authorize" || line === "authorize_windows") {
    fixture.layout = line === "authorize_windows";
    paint();
    return reply("ready");
  }
  const arg = JSON.parse(atob(line));
  if (!["list_windows","set_window_frame"].includes(arg.op)) return mac(url,init);
  fixture.actions.push(arg);
  const encode = v => reply("window " + btoa(String.fromCharCode(...new TextEncoder().encode(JSON.stringify(v)))));
  if (!fixture.layout) return encode({ok:false,error:"window_access_disabled"});
  if (arg.op === "list_windows") return encode({ok:true,windows,truncated:false});
  const w = windows.find(w => w.window_id === arg.window_id);
  if (!w) return encode({ok:false,error:"window_changed"});
  const {op, ...bounds} = arg;
  Object.assign(w,bounds);
  paint();
  return encode({ok:true,...bounds});
};
"""


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        page.add_init_script(DESKTOP)
        errors, results, observations = [], [], []
        page.on("pageerror", lambda _: errors.append("browser"))
        with page.expect_websocket() as opened:
            page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        ws = opened.value

        def receive(raw):
            e = event(raw)
            if e.get("type") == "error":
                errors.append("gateway")
            if e.get("event") == "action_screen":
                observations.append(e)
            if e.get("type") == "tool_result":
                results.append((e["tool"], e["status"], e["result"].get("verified")))
                print(*results[-1], flush=True)

        ws.on("framereceived", receive)
        page.wait_for_selector("#connection.ready", timeout=20000)
        select_model(page, os.environ.get("RT_BENCH_MODEL", "Qwen/Qwen4-35B-A3B"))
        page.locator("#share").click()
        page.locator("#allowControls").click()
        expect(page.locator("#allowControls")).to_be_checked()
        arm = page.locator("#allowWindows")
        expect(arm).not_to_be_checked()
        assert not page.evaluate("syntheticDisplay.layout")
        arm.click()
        expect(arm).to_be_checked()
        assert page.evaluate("syntheticDisplay.layout")
        # Revocation must revoke layout in the helper as well as the browser.
        arm.click()
        expect(page.locator("#allowControls")).to_be_checked()
        assert not page.evaluate("syntheticDisplay.layout")
        arm.click()
        expect(arm).to_be_checked()
        page.locator("#question").fill(
            "Can you split the full screen with the Realtime browser on the right side "
            "and the realtime swarm window on the left side?")
        with ws.expect_event("framereceived", predicate=lambda raw:
                             event(raw).get("type") in ("answer_done", "error"), timeout=65000):
            page.locator("#send").click()
        windows = page.evaluate("syntheticDisplay.windows")
        frames = [(w["window_id"],w["x"],w["y"],w["width"],w["height"]) for w in windows]
        print("Actual layout", frames, flush=True)
        assert not errors, errors
        assert frames == [(31,500,0,500,1000),(77,0,0,500,1000)]
        assert results.count(("set_window_frame","ok",True)) == 2
        assert observations and all(e["status"] == "ok" and e["capture_ms"] >= 0
                                    and e["settle_ms"] >= 0 for e in observations), observations
        print("Screen wait and capture ms", [(e["settle_reason"],e["settle_ms"],e["capture_ms"])
                                             for e in observations], flush=True)
        assert any(t == "list_windows" for t,_,_ in results)
        assert all(t in ("list_windows","view_window","set_window_frame") and status == "ok"
                   for t,status,_ in results), results
        expect(page.locator("#chat .receipt[data-tool=set_window_frame]")).to_have_count(2)
        page.locator("#stopShare").click()
        page.locator("#share").click()
        expect(arm).to_be_checked()
        assert page.evaluate("syntheticDisplay.layout")
        # An old, already-authorized helper is not a permissions denial.
        arm.click()
        expect(arm).not_to_be_checked()
        page.evaluate("syntheticDisplay.oldHelper=true")
        arm.click()
        expect(page.locator("#controlsStatus")).to_contain_text("updated Voice Lab Controls.app")
        expect(page.locator("#allowControls")).not_to_be_checked()
        assert not page.evaluate("syntheticDisplay.layout")
        browser.close()
        print("Covered window placed, both bounds verified, explicit grant restored.")


if __name__ == "__main__":
    try:
        run()
    except Exception as exc:
        print("Failure", type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__)
                                              if f.filename == __file__])
        raise SystemExit(1)
