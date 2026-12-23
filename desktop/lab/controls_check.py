"""Prime-only Voice Lab browser check. Synthetic screen, real wire encoding, no Mac input."""
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright
from click_check import BASE, FIXTURE


# Keep the real lab handshake, but intercept the local helper entirely in
# memory and inject deterministic model actions after the connection is ready.
CONTROLS = FIXTURE.replace(
    "fixture.receipts.push({type,id,", "fixture.receipts.push({...JSON.parse(raw),type,id,"
) + """
fixture.actions = [];
fixture.blocked = [];
fixture.cursor = [];
fixture.ack = 'ready';
fixture.protocol = '2';
fixture.inspections = 0;
fixture.surface = 'monitor';
const originalFetch = window.fetch.bind(window);
window.fetch = async (url, init) => {
  if (!String(url).startsWith('http://127.0.0.1:49991/')) return originalFetch(url, init);
  const [key, stamp, line] = init.body.split(' ');
  if (key !== 'b'.repeat(64) || !/^\\d{16}$/.test(stamp)) throw Error('invalid envelope');
  if (url.endsWith('/mark')) {
    const command = init.body.split(' ').slice(2).join(' ');
    if (["begin","end"].includes(command.split(" ").at(-1))) fixture.cursor.push(command);
    else (command.includes("blocked ") ? fixture.blocked : fixture.marks).push(command);
    if (fixture.markerError) throw Error('display helper unavailable');
    return new Response(null,{status:204});
  }
  if (url.endsWith('/click')) {
    if (line !== 'authorize') fixture.clicks.push(line);
    return new Response(line === 'authorize' ? 'ready' : 'posted');
  }
  if (!url.endsWith('/action')) throw Error('unknown helper path');
  let status = fixture.ack;
  if (line === 'capabilities') {
    fixture.inspections++;
    status = fixture.protocol === '1' ? 'controls_update_required' : 'ready';
  } else if (line !== 'authorize') {
    const msg = JSON.parse(new TextDecoder().decode(Uint8Array.from(atob(line), c=>c.charCodeAt(0))));
    fixture.actions.push(msg);
    if (msg.op === 'reset' || msg.op === 'release') {
      if (!init.keepalive) throw Error('cleanup must survive pagehide');
      status = 'released';
    } else if (msg.op === fixture.delay) {
      return new Promise((_,reject) => init.signal.addEventListener('abort', () => {
        fixture.aborted = true;
        reject(new Error('aborted'));
      }));
    } else status = fixture.failure || (msg.op === 'draw' ? 'drawn' : 'posted');
  }
  return new Response(status,{headers:{'X-Voice-Lab-Helper':'VoiceLabControls',
    'X-Voice-Lab-Protocol':fixture.protocol,
    'X-Voice-Lab-Indicator':fixture.nativeIndicator ? 'native' : ''}});
};
"""


def run():
    token = (Path.home() / ".rt-lab-token").read_text().strip()
    assert re.fullmatch("[0-9a-fA-F]{64}", token)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 900},
                                screen={"width": 1280, "height": 720})
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.add_init_script(CONTROLS)
        page.goto(BASE + "/#" + token + ".49991." + "b" * 64)
        page.wait_for_selector("#connection.ready", timeout=20000)
        expect(page.locator("#sync")).to_have_text("Applied")
        page.evaluate("syntheticDisplay.scripted = true")
        arm, clicks = page.locator("#allowControls"), page.locator("#allowClicks")
        clear = page.locator("#clearDrawing")
        source = seq = 100

        def emit(message_type, **data):
            page.evaluate("msg => syntheticDisplay.emit(msg)", {"type": message_type, **data})

        def receipt(kind, identifier):
            result = page.wait_for_function(
                "([type,id]) => syntheticDisplay.receipts.find(m => m.type===type && m.id===id)",
                arg=[kind, identifier], timeout=5000).json_value()
            assert not errors, errors
            return result

        def frame():
            nonlocal source
            source += 1
            emit("view_window", id=source, tool="view_window")
            assert receipt("frame", source)["ok"]

        def action(name, error=None, **args):
            nonlocal seq
            seq += 1
            emit("action", tool=name, id=seq, frame_id=source, args=args)
            result = receipt("action_result", seq)
            assert result["ok"] == (error is None) and result.get("error") == error, result
            if not error:
                assert result["status"] == {"release":"released", "draw":"drawn", "action":"completed"}.get(name, "posted")

        def latest():
            return page.evaluate("syntheticDisplay.actions.at(-1)")

        def share(surface="monitor"):
            page.evaluate("v => syntheticDisplay.surface=v", surface)
            page.locator("#eachTurn").uncheck()
            page.locator("#share").click()
            expect(page.locator("#shareStatus")).to_contain_text("Sharing ")
            expect(arm).not_to_be_checked()

        share("window")
        assert page.evaluate("syntheticDisplay.inspections") == 0
        assert page.evaluate("syntheticDisplay.cursor") == []
        expect(arm).to_be_disabled()
        emit("transcript",turn=1,text="Draw on my window.")
        frame()
        action("draw", "monitor_required", commands="pen 1,1 2,2")
        emit("answer_done")
        page.locator("#stopShare").click()
        page.evaluate("syntheticDisplay.protocol = '1'")
        share()
        expect(page.locator("#controlsStatus")).to_contain_text("updated Voice Lab Controls.app")
        assert page.evaluate("syntheticDisplay.inspections") == 1
        assert not page.evaluate("syntheticDisplay.actions.length")
        assert page.evaluate("syntheticDisplay.cursor") == ["begin"]
        emit("transcript",turn=2,text="Try the controls.")
        frame()
        action("move", "controls_not_enabled", x=10, y=90)
        commands = "text1 red 30 80,24: Café ☕"
        action("draw",commands=commands)
        assert latest() == dict(op="draw", commands=commands, width=1280, height=720)
        clear.click()
        expect(clear).to_be_hidden()
        assert latest()["commands"] == "clear"
        page.evaluate("syntheticDisplay.ack = 'accessibility_denied'")
        arm.click()
        expect(page.locator("#controlsStatus")).to_contain_text("~/Applications/Voice Lab Controls.app")
        expect(arm).not_to_be_checked()
        page.evaluate("syntheticDisplay.ack = 'ready'")
        arm.click()
        expect(arm).to_be_checked()
        expect(clicks).not_to_be_checked()
        shortcut = dict(modifiers=["cmd"], key="tab")
        action("hotkey", "fresh_screenshot_required", **shortcut)
        expect(page.locator("#allowWindows")).to_be_disabled()
        frame()
        before = page.evaluate("syntheticDisplay.actions.length")
        action("hotkey", "controls_update_required", **shortcut)
        action("press", "controls_update_required", key="f5")
        action("list_windows", "controls_update_required")
        action("action", "controls_update_required", commands=[
            dict(op="click", x=800, y=750), dict(op="hotkey", **shortcut)])
        assert page.evaluate("syntheticDisplay.actions.length") == before
        expect(arm).to_be_checked()
        frame()
        action("press", key="enter")
        assert latest() == dict(op="press", key="enter")
        arm.uncheck()
        page.evaluate("syntheticDisplay.protocol = '2'")
        # The box stays off until the asynchronous permission reply arrives.
        arm.click()
        expect(arm).to_be_checked()
        expect(page.locator("#allowWindows")).to_be_enabled()
        expect(page.locator("#controlsStatus")).not_to_contain_text("updated Voice Lab Controls.app")
        print("Passive inspection, honest legacy receipts, basic input and upgraded controls passed.")
        print("Window share blocked. Full-screen drawing, local clear, denied access and pre-grant frame checks passed.")
        frame()
        action("move","invalid_arguments",x=-1,y=500)
        action("drag","invalid_arguments",x=800,y=750,to_x=800)
        action("drag","invalid_arguments",x=800,y=750,to_x=800,to_y=750)
        action("drag",x=800,y=750,to_x=800,to_y=720)
        assert page.evaluate("syntheticDisplay.actions.slice(-3)") == [
            dict(op="drag",x=800,y=750,button="left"),dict(op="move",x=800,y=720),
            dict(op="release",button="left")]
        action("click","invalid_arguments",button="extra")
        before = page.evaluate("syntheticDisplay.actions.length")
        action("hold", "hold_requires_release_in_same_action", key="cmd")
        action("hotkey", "invalid_arguments", modifiers=["cmd", "cmd"], key="tab")
        action("hotkey", "invalid_arguments", modifiers=["cmd"], key="shift")
        assert page.evaluate("syntheticDisplay.actions.length") == before
        action("hotkey", **shortcut)
        assert latest() == dict(op="hotkey", **shortcut)
        assert page.evaluate("syntheticDisplay.actions.length") == before + 1
        modified_drag = [dict(op="hold", key="shift"), dict(op="move", x=500, y=500),
                         dict(op="drag", button="middle"), dict(op="move", x=800, y=750),
                         dict(op="release", button="middle"), dict(op="release", key="shift")]
        action("action", commands=modified_drag)
        assert page.evaluate("syntheticDisplay.actions.slice(-6)") == modified_drag
        action("scroll",dy=500,dx=-35)
        assert latest() == dict(op="scroll",dy=500,dx=-35)
        action("scroll","invalid_arguments",dy=-350,x=800)
        action("scroll",dy=-350,x=800,y=750)
        assert page.evaluate("syntheticDisplay.actions.slice(-2)") == [
            dict(op="move",x=800,y=750),dict(op="scroll",dy=-350)]
        action("drag",button="right")
        page.evaluate("syntheticDisplay.offset += 5000")
        action("press","hold_expired",key="w")
        assert latest() == dict(op="release")
        frame()
        action("press",key="page down")
        action("text",text="Hello, 東京\n🎤")
        assert latest() == dict(op="text",text="Hello, 東京\n🎤")
        action("click",button="right",x=800,y=750)
        action("scroll","fresh_screenshot_required",dy=-350,x=800,y=750)
        assert page.evaluate("syntheticDisplay.blocked.at(-1)") == "blocked 800 750"
        assert latest()["op"] == "click"
        action("click","fresh_screenshot_required",button="middle")
        frame()
        action("click",button="middle")
        frame()
        emit("click",tool="click",frame_id=source,id=887,x=273,y=690)
        assert receipt("click_result",887)["ok"]
        page.wait_for_function("() => syntheticDisplay.marks.at(-1) === '273 690'")
        action("text",text="Hello after the click")
        action("press",key="tab")
        assert latest() == dict(op="press",key="tab")
        action("hotkey", **shortcut)
        assert latest() == dict(op="hotkey", **shortcut)
        page.wait_for_function("() => syntheticDisplay.marks.at(-1) === 'hide'")
        action("move","fresh_screenshot_required",x=1,y=2)
        page.evaluate("syntheticDisplay.offset += 13000")
        action("text","fresh_screenshot_required",text="expired")
        frame()
        # A denied change to clicks only must never retain keyboard access.
        page.evaluate("""window.realStatus = window.voiceLabClickStatus;
            window.voiceLabClickStatus = async () => 'accessibility_denied'""")
        clicks.click()
        expect(page.locator("#clickStatus")).to_contain_text("~/Applications/Voice Lab Clicks.app")
        expect(clicks).not_to_be_checked()
        expect(arm).not_to_be_checked()
        action("press","controls_not_enabled",key="enter")
        page.evaluate("window.voiceLabClickStatus = window.realStatus")
        arm.click()
        expect(arm).to_be_checked()
        frame()
        clicks.click()
        expect(clicks).to_be_checked()
        expect(arm).not_to_be_checked()
        action("press","controls_not_enabled",key="enter")
        arm.click()
        expect(arm).to_be_checked()
        expect(clicks).not_to_be_checked()
        action("press","fresh_screenshot_required",key="enter")
        frame()
        modifier_click = [dict(op="hold", key="cmd"), dict(op="click", button="left", x=800, y=750),
                          dict(op="release")]
        action("action", commands=modifier_click)
        assert page.evaluate("syntheticDisplay.actions.slice(-3)") == modifier_click
        frame()
        emit("click",tool="click",frame_id=source,id=888,x=800,y=750)
        assert receipt("click_result",888)["ok"] and latest()["button"] == "left"
        assert page.evaluate("syntheticDisplay.clicks") == []
        frame()
        action("drag",button="middle")
        emit("silence")
        assert latest()["op"] == "drag"
        emit("answer_done")
        assert latest() == dict(op="release")
        print("UTF-8, scrolling, mouse buttons, drag, modifier + click, barge-in and turn cleanup passed.")
        emit("transcript",turn=3,text="Check the screen again.")
        action("move","fresh_screenshot_required",x=1,y=2)
        frame()
        page.evaluate("""async () => {
          const probe = syntheticDisplay.probe = document.createElement('video');
          probe.muted = true;
          probe.srcObject = new MediaStream([syntheticDisplay.track]);
          await probe.play();
          const ctx = syntheticDisplay.canvas.getContext('2d');
          ctx.fillStyle = 'black';
          ctx.fillRect(950,480,150,120);
        }""")
        page.wait_for_function("""() => {
          const ctx = document.createElement('canvas').getContext('2d');
          ctx.drawImage(syntheticDisplay.probe, 1024, 540, 1, 1, 0, 0, 1, 1);
          return ctx.getImageData(0,0,1,1).data[2] < 10;
        }""")
        action("drag","fresh_screenshot_required",x=800,y=750,button="left")
        action("drag","fresh_screenshot_required",x=800,y=750,to_x=800,to_y=700)
        action("click","fresh_screenshot_required",x=800,y=750,button="right")
        action("scroll","fresh_screenshot_required",x=800,y=750,dy=-200)
        assert page.evaluate("syntheticDisplay.blocked.slice(-2)") == ["blocked 800 750"] * 2
        frame()
        action("drag",button="middle")
        page.evaluate("syntheticDisplay.offset += 13000")
        action("release")
        action("text","fresh_screenshot_required",text="expired")
        frame()
        action("drag",button="right")
        clicks.click()
        expect(clicks).to_be_checked()
        expect(arm).not_to_be_checked()
        assert latest() == dict(op="reset")
        action("drag","controls_not_enabled",button="middle")
        arm.click()
        expect(arm).to_be_checked()
        expect(clicks).not_to_be_checked()
        frame()
        action("drag",button="middle")
        emit("error",turn=3,text="Fixture")
        assert latest() == dict(op="release")
        action("drag",button="middle")
        emit("trace",stage="chat",kind="tool_result",data=dict(
            id="bad-args",status="invalid_arguments",tool="press",result={"ok":False}))
        assert latest() == dict(op="release")
        action("draw",commands="bg on red")
        arm.uncheck()
        expect(clear).to_be_hidden()
        assert latest() == dict(op="reset")
        arm.click()
        expect(arm).to_be_checked()
        action("press","fresh_screenshot_required",key="enter")
        frame()
        page.evaluate("syntheticDisplay.failure = 'input_failed'")
        action("hotkey","input_failed",**shortcut)
        assert latest() == dict(op="reset")
        expect(arm).not_to_be_checked()
        print("Moved targets, expired frames, click revoke, error cleanup, disarm, re-arm and unconfirmed input passed.")
        page.evaluate("syntheticDisplay.failure = null")
        arm.click()
        expect(arm).to_be_checked()
        emit("answer_done")
        page.locator("#eachTurn").check()
        page.locator("#setting-maxImageEdge").evaluate("""el => {
          el.value = 640;
          el.dispatchEvent(new Event('input'));
        }""")
        source = 4
        emit("turn_capture",turn=source)
        record = page.evaluate("syntheticDisplay.receipts.at(-1)")
        assert record["type"] == "turn_frame" and record["turn"] == source and record["attached"]
        emit("transcript",turn=source,source="speech",text="Draw on the screen.")
        emit("trace",stage="chat",kind="attachment",data=dict(status="ok",tag=record["tag"],frame_id=source))
        action("draw",commands=commands)
        assert latest() == dict(op="draw",commands=commands,width=640,height=360)
        page.locator("#setting-hold_enabled").evaluate("el => el.click()")
        action("hotkey","tool_disabled",**shortcut)
        action("action","tool_disabled",commands=modified_drag)
        assert latest()["op"] == "draw"
        action("move",x=10,y=20)
        print("Automatic screenshot dimensions, disabled Hold and independent Move passed.")
        # Revoke Move immediately after the native move, before the wheel.
        page.evaluate("""() => {
          const original = window.voiceLabAction;
          window.voiceLabAction = async (...args) => {
            const result = await original(...args);
            if (args[0].op === 'move') {
              document.querySelector('#setting-move_enabled').click();
              window.voiceLabAction = original;
            }
            return result;
          };
        }""")
        action("scroll","tool_disabled",x=720,y=500,dy=-300)
        assert latest() == dict(op="move",x=720,y=500)
        page.locator("#setting-move_enabled").evaluate("el => el.click()")
        page.evaluate("syntheticDisplay.delay = 'drag'")
        emit("action",id=900,tool="drag",frame_id=source,args={"button":"left"})
        assert latest() == dict(op="drag",button="left")
        page.locator("#stop").click()
        assert not receipt("action_result",900)["ok"]
        assert page.evaluate("syntheticDisplay.aborted") and latest() == dict(op="reset")
        expect(arm).not_to_be_checked()
        expect(page.locator("#sharing")).to_be_hidden()
        assert page.evaluate("syntheticDisplay.cursor") == ["begin","end"]
        print("Stop aborted pending drag, reset held state and stopped sharing. No native devices accessed.")
        browser.close()


if __name__ == "__main__":
    run()
