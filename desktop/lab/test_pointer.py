"""Exercise the Voice Lab bridge. Optional passive overlay test. No mouse events."""
from contextlib import ExitStack
from http.client import HTTPConnection
import base64
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import unittest


bridge = runpy.run_path(str(Path(__file__).with_name("connect.py")))


class PointerBridge(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        read, write = os.pipe()
        acks = cleanup.enter_context(os.fdopen(read, "rb"))
        self.ack = cleanup.enter_context(os.fdopen(write, "wb", buffering=0))
        self.commands = []
        self.status = b"posted"
        self.stale = False
        self.restarts = 0

        def restart():
            self.restarts += 1
            return self, acks

        test = self

        class ControlsSink:
            def write(self, command):
                test.controls.append(command)
                stamp = command.split()[1]
                test.ack.write(stamp + b" " + test.status + b"\n")
                return len(command)

            def flush(self):
                pass

        self.controls = []
        control_sink = self.control_sink = ControlsSink()
        self.acks = acks

        def restart_controls():
            self.restarts += 1
            return control_sink, acks, b"ready", 2

        self.events = []
        self.indicator = self.events.append
        endpoint = bridge["marker_endpoint"](cleanup, 48123, self, acks, restart=restart,
                                             controls=(control_sink, acks, b"ready", 2),
                                             restart_controls=restart_controls,
                                             indicator=lambda event: self.indicator(event))
        _, port, self.key = endpoint.split(b".")
        self.port = int(port)

    def write(self, command):
        self.commands.append(command)
        fields = command.split()
        if fields[0] in (b"click", b"status", b"authorize"):
            stamp = b"0" if self.stale else fields[1]
            self.ack.write(stamp + b" " + self.status + b"\n")
        return len(command)

    def flush(self):
        pass

    def send(self, body, path="/click", stamp=None, origin="http://127.0.0.1:48123"):
        stamp = stamp or time.time_ns() // 1000
        data = self.key + b" " + str(stamp).encode() + b" " + body
        conn = HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("POST", path, body=data, headers={"Content-Type": "text/plain", "Origin": origin})
            reply = conn.getresponse()
            self.indicator_header = reply.getheader("X-Voice-Lab-Indicator")
            self.protocol_header = reply.getheader("X-Voice-Lab-Protocol")
            if reply.status in (200, 204):
                self.assertEqual(reply.getheader("X-Voice-Lab-Helper"),
                                 "VoiceLabControls" if path == "/action" else "VoiceLabClicks")
                if self.protocol_header is not None:
                    self.assertEqual(path, "/action")
                    self.assertIn("X-Voice-Lab-Protocol", reply.getheader("Access-Control-Expose-Headers"))
            return reply.status, reply.read()
        finally:
            conn.close()

    def test_capability_negotiation_rejects_ambiguous_native_answers(self):
        probe = bridge["controls_protocol"]
        for self.status, protocol in [(b"protocol_2", 2), (b"invalid_arguments", 1)]:
            self.assertEqual(probe(self.control_sink, self.acks), protocol)
        for self.status in [b"ready", b"accessibility_denied", b"posted", b"protocol_0"]:
            with self.assertRaises(OSError):
                probe(self.control_sink, self.acks)
        for line in self.controls:
            self.assertRegex(line, rb"^capabilities [0-9]{16}\n$")

    def test_protocol_inspection_is_passive_and_does_not_confirm_access(self):
        self.status = b"accessibility_denied"
        self.assertEqual(self.send(b"authorize", "/action"), (200, self.status))
        self.assertEqual(self.protocol_header, "2")
        before = self.controls.copy()
        self.assertEqual(self.send(b"capabilities", "/action"), (200, b"ready"))
        self.assertEqual(self.protocol_header, "2")
        self.assertEqual(self.send(b"capabilities", "/action", origin="null")[0], 403)
        self.assertIsNone(self.protocol_header)
        self.assertEqual(self.send(b"capabilities 100x100", "/action")[0], 403)
        self.assertEqual(self.send(b"capabilities", "/click")[0], 403)
        self.assertEqual(self.controls, before)
        self.assertFalse(self.commands or self.events or self.restarts)
        # Only the user's next explicit grant may restart a denied helper.
        self.status = b"ready"
        self.assertEqual(self.send(b"authorize", "/action"), (200, self.status))
        self.assertEqual(self.restarts, 1)
        self.ack.close()
        self.assertEqual(self.send(b"capabilities", "/action"), (200, b"helper_unavailable"))
        self.assertEqual(self.restarts, 1)

    def test_legacy_unsupported_inputs_never_reach_native_and_regular_keys_still_work(self):
        def restart():
            self.restarts += 1
            return self.control_sink, self.acks, b"ready", 2

        with ExitStack() as cleanup:
            endpoint = bridge["marker_endpoint"](
                cleanup, 48123, None, None, controls=(self.control_sink, self.acks, b"ready", 1),
                restart_controls=restart)
            _, port, self.key = endpoint.split(b".")
            self.port = int(port)
            upgrade = (200, b"controls_update_required")
            self.assertEqual(self.send(b"capabilities", "/action"), upgrade)
            self.assertEqual(self.send(b"authorize_windows 1440x900", "/action"), upgrade)
            for action in [
                dict(op="hotkey", modifiers=["cmd"], key="tab"),
                dict(op="press", key="f3"), dict(op="hold", key="F12"),
                dict(op="list_windows"), dict(op="set_window_frame", window_id=1),
            ]:
                payload = base64.b64encode(json.dumps(action).encode())
                self.assertEqual(self.send(payload, "/action"), upgrade)
                self.assertEqual(self.protocol_header, "1")
            self.assertFalse(self.controls or self.commands or self.events or self.restarts)
            self.status = b"ready"
            self.assertEqual(self.send(b"authorize", "/action"), (200, b"ready"))
            self.assertEqual(self.protocol_header, "1")
            self.status = b"posted"
            payload = base64.b64encode(b'{"op":"press","key":"tab"}')
            self.assertEqual(self.send(payload, "/action"), (200, b"posted"))
            self.assertEqual(len(self.controls), 2)
            self.status = b"accessibility_denied"
            self.assertEqual(self.send(b"authorize", "/action"), (200, self.status))
            self.status = b"ready"
            self.assertEqual(self.send(b"authorize_windows", "/action"), (200, b"ready"))
            self.assertEqual(self.protocol_header, "2")
            self.assertEqual(self.restarts, 1)

    def test_indicator_only_follows_confirmed_mouse_input(self):
        self.assertEqual(self.send(b"273 690"), (200, b"posted"))
        self.assertEqual(self.indicator_header, "native")
        self.assertEqual(self.send(b"500 300", "/mark"), (204, b""))
        for obj, status in [
            (dict(op="drag", button="middle", x=0, y=1000), b"posted"),
            (dict(op="move", x=710, y=21), b"posted"),
            (dict(op="text", text="private"), b"posted"),
            (dict(op="release", key="shift"), b"released"),
            (dict(op="release", button="middle"), b"released"),
            (dict(op="click", button="right"), b"posted"),
            (dict(op="click", x=3, y=4), b"input_busy"),
            (dict(op="reset"), b"released"),
        ]:
            self.status = status
            data = base64.b64encode(json.dumps(obj).encode())
            self.assertEqual(self.send(data, "/action"), (200, status))
        self.assertEqual(self.events, ["click 273 690", "down middle 0 1000", "move 710 21",
                                      "up middle", "click", "hide"])

    def test_window_grant_is_separate_and_window_receipts_are_scoped(self):
        self.status = b"ready"
        self.assertEqual(self.send(b"authorize_windows 1920x1080","/action"), (200,b"ready"))
        self.assertEqual(self.controls[-1].split()[0::2], [b"authorize_windows", b"1920x1080"])
        self.assertEqual(self.send(b"authorize_windows 0x700","/action")[0],403)
        self.assertEqual(self.send(b"authorize_windows","/click")[0],403)
        self.status = b"window " + base64.b64encode(json.dumps({"ok":True, "windows":[
            {"app":"Codex","title":"Covered" * 12,"window_id":i} for i in range(1,20)
        ]}).encode())
        self.assertGreater(len(self.status),96)
        payload = base64.b64encode(json.dumps(dict(op="list_windows")).encode())
        self.assertEqual(self.send(payload,"/action"),(200,self.status))
        self.assertFalse(self.events)
        # An unsolicited window list cannot become a successful key receipt.
        key = base64.b64encode(json.dumps(dict(op="press",key="tab")).encode())
        self.assertEqual(self.send(key,"/action"),(200,b"helper_unavailable"))

    def test_partial_window_response_and_out_of_order_stamps(self):
        read = bridge["read_receipt"]
        from unittest.mock import patch
        with patch.object(bridge["os"], "read", side_effect=[b"123 win", b"dow YWJj\n"]), \
             patch.object(bridge["select"], "select",return_value=([self.ack],[],[])):
            self.assertEqual(read(self.ack,b"123",True), b"window YWJj")
        with patch.object(bridge["os"], "read", return_value=b"124 posted\n"), \
             patch.object(bridge["select"], "select",return_value=([self.ack],[],[])):
            self.assertIsNone(read(self.ack,b"123",True))

    def test_lost_indicator_does_not_change_the_input_receipt(self):
        def gone(event):
            raise BrokenPipeError()
        self.indicator = gone
        self.assertEqual(self.send(b"10 20"), (200, b"posted"))
        self.assertIsNone(self.indicator_header)
        self.assertEqual(len(self.commands), 1)

    def test_cursor_share_lifecycle_is_passive(self):
        for command in (b"begin", b"end", b"screen 1280x720 begin", b"screen 1280x720 end"):
            self.assertEqual(self.send(command, "/mark"), (204,b""))
            self.assertEqual(self.events[-1], command.decode())
        for bad in (b"begin 0 0", b"end click", b"screen 0x720 begin", b"screen 8x8 end 1"):
            self.assertEqual(self.send(bad, "/mark")[0], 403)
        self.assertFalse(self.controls or self.commands)

    def test_scroll_indicator_and_blocked_target_cannot_post_input(self):
        def scroll(**kwargs):
            data = base64.b64encode(json.dumps(dict(op="scroll", **kwargs)).encode())
            self.assertEqual(self.send(data,"/action"), (200,self.status))
        scroll(dy=-370)
        scroll(dy=500,dx=-35,_screen=[1280,720])
        self.status = b"input_busy"
        scroll(dy=1)
        self.assertEqual(self.events, ["scroll 0 -370", "screen 1280x720 scroll -35 500"])
        self.assertEqual(self.send(b"blocked 45 600","/mark"), (204,b""))
        self.assertEqual(self.send(b"screen 1280x720 blocked 5 900","/mark"), (204,b""))
        self.assertEqual(self.events[-2:], ["blocked 45 600","screen 1280x720 blocked 5 900"])
        for bad in [b"blocked 1001 0", b"screen 0x720 blocked 5 10", b"scroll 0 200"]:
            self.assertEqual(self.send(bad,"/mark")[0], 403)
        self.assertEqual(len(self.controls),3)
        self.assertFalse(self.commands)

    def test_native_marker_waits_for_display_match_without_input_helpers(self):
        sent = []
        def panel(stamp, command):
            sent.append(command)
            return b"multiple_displays" if command.startswith(b"screen") else b""
        with ExitStack() as cleanup:
            endpoint = bridge["marker_endpoint"](cleanup, 48123, None, None, panel=panel)
            _, port, self.key = endpoint.split(b".")
            self.port = int(port)
            self.assertEqual(self.send(b"10 20", "/mark"), (204, b""))
            self.assertEqual(self.send(b"hide", "/mark"), (204, b""))
            scoped = b"screen 1280x720 point 10 20"
            self.assertEqual(self.send(scoped, "/mark"), (200, b"multiple_displays"))
            self.assertEqual(self.send(b"10 20", "/click"), (200, b"helper_unavailable"))
            self.assertEqual(sent, [b"point 10 20", b"hide", scoped])

    def test_screen_authorization_and_input(self):
        stamp = time.time_ns() // 1000
        self.status = b"accessibility_denied"
        self.assertEqual(self.send(b"authorize 2160x3840", "/action", stamp), (200, self.status))
        self.assertEqual(self.controls[-1], f"authorize {stamp} 2160x3840\n".encode())
        self.status = b"ready"
        self.assertEqual(self.send(b"authorize 2160x3840", "/action"), (200, self.status))
        self.assertEqual(self.restarts, 1)
        self.assertRegex(self.controls[-1], rb"^authorize [0-9]{16} 2160x3840\n$")
        payload = base64.b64encode(b'{"op":"click","_screen":[2160,3840],"x":0,"y":1000}')
        self.status = b"posted"
        self.assertEqual(self.send(payload, "/action"), (200, self.status))
        self.assertTrue(self.controls[-1].endswith(b" " + payload + b"\n"))
        self.status = b"display_changed"
        self.assertEqual(self.send(payload, "/action"), (200, self.status))
        self.assertEqual(self.events, ["screen 2160x3840 click 0 1000"])
        self.assertFalse(self.commands)

    def test_scoped_marker_only_uses_indicator(self):
        stamp = time.time_ns() // 1000
        point = b"screen 3840x2160 point 1000 1000"
        self.assertEqual(self.send(point, "/mark", stamp), (204, b""))
        self.assertEqual(self.send(point, "/mark", stamp), (200, b"click_expired"))
        self.assertEqual(self.send(b"screen 3840x2160 hide", "/mark"), (204, b""))
        self.assertEqual(self.events, [point.decode(), "screen 3840x2160 hide"])
        self.indicator = lambda _: (_ for _ in ()).throw(BrokenPipeError())
        self.assertEqual(self.send(point, "/mark"), (200, b"helper_unavailable"))
        self.assertFalse(self.commands)
        self.assertFalse(self.controls)

    def test_screen_rejection(self):
        for size in (b"0x1", b"1x", b"1x-3", b"1x32769", b"1x2 3", b"1x2\n"):
            self.assertEqual(self.send(b"authorize " + size, "/action")[0], 403)
            self.assertEqual(self.send(b"screen " + size + b" hide", "/mark")[0], 403)
        for size in ([1], [1, 2, 3], [True, 4], "123", [1, 0], [1, 32769]):
            data = base64.b64encode(json.dumps(dict(op="click", _screen=size)).encode())
            self.assertEqual(self.send(data, "/action")[0], 403)
        for event in (b"down left", b"point 1001 0", b"click 10 20", b"point 0 1 hide"):
            self.assertEqual(self.send(b"screen 1920x1080 " + event, "/mark")[0], 403)
        self.assertEqual(self.send(b"authorize 1x1", "/click")[0], 403)
        self.assertEqual(self.send(b"screen 1920x1080 hide", "/mark", origin="null")[0], 403)
        self.assertFalse(self.commands or self.controls or self.events)

    def test_controls_do_not_reach_legacy_click_helper(self):
        for payload, status in [
            ({"op": "text", "text": "👋" * 500}, b"posted"),
            ({"op": "hotkey", "modifiers": ["cmd"], "key": "tab"}, b"posted"),
            ({"op": "press", "key": "f3"}, b"posted"),
            ({"op": "draw", "commands": "text1 2,3: hello"}, b"drawn"),
            ({"op": "release"}, b"released"),
        ]:
            data = base64.b64encode(json.dumps(payload).encode())
            stamp = time.time_ns() // 1000
            self.status = status
            self.assertEqual(self.send(data, "/action", stamp), (200, status))
            self.assertEqual(self.controls[-1], f"action {stamp} ".encode() + data + b"\n")
            self.assertEqual(self.send(data, "/action", stamp), (200, b"click_expired"))
        self.assertEqual(len(self.controls), 5)
        self.assertFalse(self.commands)

    def test_delayed_stop_survives_a_later_marker(self):
        then = time.time_ns() // 1000 - 700_000
        self.assertEqual(self.send(b"hide", "/mark"), (204, b""))
        payload = base64.b64encode(b'{"op":"hold","key":"shift"}')
        self.assertEqual(self.send(payload, "/action", then), (200, b"click_expired"))
        self.status = b"released"
        payload = base64.b64encode(b'{"op":"reset"}')
        self.assertEqual(self.send(payload, "/action", then+1), (200, b"released"))
        self.assertEqual(self.send(payload, "/action", then+1), (200, b"click_expired"))
        self.assertEqual(len(self.controls), 1)

    def test_controls_reject_unknown_ops_and_cross_origin(self):
        for body in (b"1 2", b"authorize\n", b"bad==", base64.b64encode(b"{}"),
                     base64.b64encode(b'{"op":"authorize"}'), base64.b64encode(b'{"op":[]}')):
            self.assertEqual(self.send(body, "/action")[0], 403)
        self.assertEqual(self.send(b"authorize", "/action", origin="null")[0], 403)
        self.assertFalse(self.controls)
        self.assertFalse(self.commands)

    def test_marker_and_click_are_distinct(self):
        self.assertEqual(self.send(b"1000 0", path="/mark"), (204, b""))
        self.assertEqual(self.commands, [b"1000 0\n"])
        stamp = time.time_ns() // 1000
        self.assertEqual(self.send(b"1000 0", stamp=stamp), (200, b"posted"))
        self.assertEqual(self.commands[-1], f"click {stamp} 1000 0\n".encode())
        self.assertEqual(self.send(b"1000 0", stamp=stamp), (200, b"click_expired"))
        self.assertEqual(len(self.commands), 2)
        self.status = b"accessibility_denied"
        self.assertEqual(self.send(b"status"), (200, self.status))
        self.assertEqual(self.send(b"authorize"), (200, self.status))
        self.stale = True
        self.assertEqual(self.send(b"100 50"), (200, b"helper_unavailable"))

    def test_rejects_invalid_requests_before_pipe(self):
        for command in (b"-1 0", b"1001 50", b"hide", b"1 2\n3 4"):
            self.assertEqual(self.send(command)[0], 403)
        self.assertEqual(self.send(b"status", path="/mark")[0], 403)
        self.assertEqual(self.send(b"authorize", path="/mark")[0], 403)
        self.assertEqual(self.send(b"1 2", origin="http://127.0.0.1:48124")[0], 403)
        self.assertEqual(self.send(b"1 2", stamp=time.time_ns() // 1000 - 400_000),
                         (200, b"click_expired"))
        self.key = b"0" * 64
        self.assertEqual(self.send(b"1 2")[0], 403)
        self.assertEqual(self.commands, [])

    def test_only_new_consent_restarts_after_denial(self):
        self.status = b"accessibility_denied"
        self.assertEqual(self.send(b"authorize"), (200, self.status))
        self.assertEqual(self.send(b"500 500"), (200, self.status))
        self.assertEqual(self.restarts, 0)
        self.status = b"ready"
        self.assertEqual(self.send(b"authorize"), (200, b"ready"))
        self.assertEqual(self.restarts, 1)
        self.assertEqual([command.split()[0] for command in self.commands],
                         [b"authorize", b"click", b"authorize"])


@unittest.skipUnless(shutil.which("node"), "Node needed for the synthetic pointer client")
class PointerClient(unittest.TestCase):
    def test_protocol_headers_and_legacy_actions(self):
        # Exercise the production client with a fake transport only. A probe
        # must never turn into an authorization or an exploratory key press.
        script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const source = require("node:fs").readFileSync(process.argv[1], "utf8");
let calls = [], reply;
const window = {};
const context = {
  window, self:{}, setTimeout, clearTimeout, AbortController, TextEncoder, btoa,
  async fetch(url, opts) {
    assert.ok(url.endsWith("/action"));
    calls.push(opts.body.split(" ").slice(2).join(" "));
    return reply;
  }
};
vm.runInNewContext(source, context);
context.installHelper("#" + "a".repeat(64) + ".49222." + "b".repeat(64));
function respond(body, protocol, status=200) {
  reply = {ok:status===200, status, text:async()=>body, headers:new Map([
    ["X-Voice-Lab-Helper","VoiceLabControls"],["X-Voice-Lab-Protocol",protocol]])};
}
(async () => {
  respond("forbidden", undefined, 403);
  assert.equal((await window.voiceLabInspectControls()).status, "old_launcher");
  respond("controls_update_required", "1");
  const legacy = await window.voiceLabInspectControls();
  assert.equal(legacy.protocol, 1);
  assert.equal(legacy.status, "controls_update_required");
  assert.deepEqual(calls, ["capabilities", "capabilities"]);
  respond("ready", "1");
  assert.equal(await window.voiceLabControlsStatus(), "ready");
  const combo = {op:"hotkey",modifiers:["cmd"],key:"tab"};
  for (const op of [combo, {op:"press",key:"f3"}, {op:"list_windows"}])
    assert.equal(await window.voiceLabAction(op), "controls_update_required");
  assert.equal(calls.length, 3);
  respond("posted", "1");
  assert.equal(await window.voiceLabAction({op:"press",key:"tab"}), "posted");
  respond("accessibility_denied", "2");
  assert.equal(await window.voiceLabControlsStatus(), "accessibility_denied");
  assert.equal(window.voiceLabControlsProtocol(), 2);
  respond("ready", "2");
  const current = await window.voiceLabInspectControls();
  assert.equal(current.protocol, 2);
  assert.equal(current.status, "ready");
  respond("posted", "2");
  assert.equal(await window.voiceLabAction(combo), "posted");
  assert.deepEqual(JSON.parse(atob(calls.at(-1))), combo);
  const stopped = new AbortController();
  stopped.abort();
  assert.equal((await window.voiceLabInspectControls(stopped.signal)).status, "click_cancelled");
  assert.equal(calls.length, 7);
})().catch(err => {console.error(err);process.exitCode=1});
"""
        subprocess.run(["node", "-e", script, str(Path(__file__).with_name("pointer.js"))],
                       check=True, timeout=5)


@unittest.skipUnless(sys.platform == "darwin" and bridge["CLICK_APP"].is_dir(),
                     "Requires the installed Voice Lab Clicks app")
class InstalledHelper(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("RT_TEST_MARKER") == "1",
                         "Opt in to briefly displaying a passive marker")
    def test_passive_marker_window(self):
        # The bridge acknowledges a pipe write. Ask WindowServer independently
        # whether the installed app has a panel at the expected coordinates.
        # Check only the helper's window geometry. No screen pixels are read.
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
            probe = str(Path(tmp) / "marker-probe")
            subprocess.run(["xcrun", "swiftc", str(Path(__file__).with_name("marker_probe.swift")),
                            "-o", probe], check=True, timeout=15)
            endpoint = bridge["pointer"](cleanup, 48123)
            self.assertTrue(endpoint)
            _, port, key = endpoint.split(b".")

            def mark(command):
                conn = HTTPConnection("127.0.0.1", int(port), timeout=2)
                try:
                    body = key + f" {time.time_ns() // 1000} ".encode() + command
                    conn.request("POST", "/mark", body=body, headers={
                        "Content-Type": "text/plain", "Origin": "http://127.0.0.1:48123"})
                    self.assertEqual(conn.getresponse().status, 204)
                finally:
                    conn.close()

            def visible():
                result = subprocess.run([probe], capture_output=True, check=True, timeout=2)
                return result.stdout.strip() == b"visible"

            self.assertFalse(visible(), "A marker is already present")
            try:
                mark(b"80 368")
                time.sleep(.12)  # Let AppKit display the first animation frame.
                self.assertTrue(visible(), "Missing marker panel at the requested position")
            finally:
                mark(b"hide")
            time.sleep(.08)
            self.assertFalse(visible(), "Marker still present after dismissal")

    @unittest.skipUnless(os.environ.get("RT_TEST_OVERLAY") == "1" and bridge["CONTROLS_APP"].is_dir(),
                         "Opt in to transparent overlay geometry check")
    def test_transparent_drawing_window(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as cleanup:
            probe = str(Path(tmp) / "overlay-probe")
            subprocess.run(["xcrun", "swiftc", str(Path(__file__).with_name("marker_probe.swift")),
                            "-o", probe], check=True, timeout=15)
            endpoint = bridge["pointer"](cleanup, 48123)
            _, port, key = endpoint.split(b".")

            def visible():
                result = subprocess.run([probe, "--controls"], capture_output=True, check=True, timeout=3)
                return result.stdout.strip() == b"visible"

            def action(payload):
                conn = HTTPConnection("127.0.0.1", int(port), timeout=2)
                try:
                    body = key + f" {time.time_ns() // 1000} ".encode() + base64.b64encode(json.dumps(payload).encode())
                    conn.request("POST", "/action", body=body, headers={
                        "Content-Type": "text/plain", "Origin": "http://127.0.0.1:48123"})
                    reply = conn.getresponse()
                    self.assertEqual(reply.status, 200)
                    return reply.read()
                finally:
                    conn.close()

            self.assertFalse(visible(), "An overlay is already present")
            try:
                # Fully transparent stroke. No device access, pixels, or keyboard events.
                self.assertEqual(action(dict(op="draw", width=1280, height=720,
                                             commands="pen #ff000000 6 1,1 150,150")), b"drawn")
                time.sleep(.14)  # The wire receipt precedes the AppKit display cycle.
                self.assertTrue(visible(), "Drawing panel did not cover the display")
            finally:
                self.assertEqual(action(dict(op="reset")), b"released")
            self.assertFalse(visible(), "Drawing panel did not close")

    def test_non_interactive_permission_check(self):
        # Exercise Launch Services, the real pipes and the browser HTTP path.
        # Never ask for authorization, open Settings or post a mouse event.
        with ExitStack() as cleanup:
            endpoint = bridge["pointer"](cleanup, 48123)
            self.assertTrue(endpoint)
            _, port, key = endpoint.split(b".")
            helpers = [("/click", "VoiceLabClicks")]
            if bridge["CONTROLS_APP"].is_dir():
                helpers.append(("/action", "VoiceLabControls"))
            for path, name in helpers * 2:
                conn = HTTPConnection("127.0.0.1", int(port), timeout=2)
                try:
                    body = key + f" {time.time_ns() // 1000} status".encode()
                    conn.request("POST", path, body=body, headers={
                        "Content-Type": "text/plain", "Origin": "http://127.0.0.1:48123"})
                    reply = conn.getresponse()
                    self.assertEqual(reply.getheader("X-Voice-Lab-Helper"), name)
                    if path == "/action":
                        self.assertIn(reply.getheader("X-Voice-Lab-Protocol"), ("1", "2"))
                    self.assertEqual(reply.status, 200)
                    self.assertIn(reply.read(), (b"ready", b"accessibility_denied", b"multiple_displays"))
                finally:
                    conn.close()


if __name__ == "__main__":
    unittest.main()
