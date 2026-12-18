"""Offline guard and protocol tests. No Mac frameworks, process launches or sockets."""
import hashlib
import json
import os
from pathlib import Path
import plistlib
import tempfile
import unittest
from unittest.mock import Mock, patch

import live_calculator as live


HASH = hashlib.sha256(b"fixture").hexdigest()
ARGV = ["--live-calculator", "--helper-sha256", HASH]
READY = dict(type="ready", platform="macos", live=True, remote=False, agent=False,
             tasks=False, voice=False, tts=False)


class Guards(unittest.TestCase):
    def test_exact_opt_ins_and_non_root_mac_required(self):
        with patch.dict(os.environ, {"RT_DISPOSABLE_MAC": "1"}), \
                patch.object(live.sys, "platform", "darwin"), \
                patch.object(live.platform, "mac_ver", return_value=("14.1", "", "")), \
                patch.object(os, "getuid", return_value=502), \
                patch.object(os, "geteuid", return_value=502) as effective:
            self.assertEqual(live.gate(ARGV), HASH)
            for argv in [[], ["--live", *ARGV[1:]], ARGV[:-1], [*ARGV, "extra"], [*ARGV[:-1], "x"]]:
                with self.assertRaises(live.Failure):
                    live.gate(argv)
            effective.return_value = 0
            with self.assertRaises(live.Failure):
                live.gate(ARGV)
            effective.return_value = 502
            del os.environ["RT_DISPOSABLE_MAC"]
            with self.assertRaises(live.Failure):
                live.gate(ARGV)

    def test_trusted_helper_only(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(live, "silent") as run:
            app = Path(folder).resolve() / "Fixture.app"
            helper = app / "Contents/Helpers/realtime-desktop"
            helper.parent.mkdir(parents=True)
            helper.write_bytes(b"fixture")
            helper.chmod(0o700)
            (app / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(
                CFBundleIdentifier="com.cdreetz.RealtimeDesktop", CFBundleExecutable="RealtimeDesktop")))
            run.return_value = 0
            self.assertEqual(live.verified_helper(app, HASH, {}), helper)
            self.assertEqual(run.call_args.args[0], [helper, "--check-host"])
            run.reset_mock()
            with self.assertRaisesRegex(live.Failure, "unexpected_helper"):
                live.verified_helper(app, "a" * 64, {})
            self.assertEqual(run.call_count, 2)  # Signature checks only
            run.side_effect = [0, 1]
            with self.assertRaisesRegex(live.Failure, "signature_failed"):
                live.verified_helper(app, HASH, {})
            run.side_effect = [0, 0, 1]
            with self.assertRaisesRegex(live.Failure, "accessibility_unavailable"):
                live.verified_helper(app, HASH, {})
            alias = app.with_name("Alias.app")
            alias.symlink_to(app)
            with self.assertRaisesRegex(live.Failure, "invalid_install"):
                live.verified_helper(alias, HASH, {})

    def test_no_commands_to_existing_or_ambiguous_calculator(self):
        desk = live.Desktop.__new__(live.Desktop)
        desk.env, desk.owned, desk.workspace = {}, None, Mock()
        ws = Mock()
        ws.recv.return_value = json.dumps(READY)
        running = Mock()
        running.bundleIdentifier.return_value = "com.apple.calculator"
        for status, apps in [(0, []), (2, []), (1, [running])]:
            desk.workspace.runningApplications.return_value = apps
            with patch.object(live, "silent", return_value=status), \
                    self.assertRaisesRegex(live.Failure, "calculator_already_running"):
                live.exercise(ws, desk)
            desk.cleanup()
        ws.send.assert_not_called()
        running.terminate.assert_not_called()

    def test_bad_link_closes_helper_without_a_connection(self):
        env = {"TMPDIR": "/unused"}
        with patch.object(live.subprocess, "Popen") as popen, \
                patch.object(live.select, "select", return_value=([1], [], [])), \
                patch.object(live.os, "read", return_value=b"http://other/#token=" + b"a"*40 + b"\n"):
            child = popen.return_value.__enter__.return_value
            connect = Mock()
            with self.assertRaisesRegex(live.Failure, "invalid_link"):
                with live.controller("fixture", env, connect):
                    self.fail("unexpected session")
            connect.assert_not_called()
            child.stdin.close.assert_called_once()
            child.wait.assert_called_once_with(timeout=4)

    def test_never_quit_a_reused_or_replaced_process(self):
        desk = live.Desktop.__new__(live.Desktop)
        desk.start, desk.owned, desk.tick, desk.window = 12.0, None, Mock(), None
        old = Mock()
        old.launchDate.return_value.timeIntervalSince1970.return_value = 11.0
        desk.calculators = Mock(return_value=[old])
        with self.assertRaisesRegex(live.Failure, "calculator_identity"):
            desk.claim()
        desk.cleanup()
        replacement = Mock()
        desk.owned = old
        desk.window = 7
        old.isTerminated.return_value = False
        desk.calculators.return_value = [replacement]
        with self.assertRaisesRegex(live.Failure, "calculator_changed"):
            desk.cleanup()
        old.terminate.assert_not_called()
        replacement.terminate.assert_not_called()

    def window_fixture(self):
        desk = live.Desktop.__new__(live.Desktop)
        desk.width, desk.window, desk.activation_options = 1440, None, 2
        desk.left, desk.right, desk.top = 25, 1440, 36
        desk.original, desk.owned, desk.workspace, desk.quartz = Mock(), Mock(), Mock(), Mock()
        desk.original.processIdentifier.return_value = 51
        desk.owned.processIdentifier.return_value = 42
        desk.original.isTerminated.return_value = False
        desk.owned.isTerminated.return_value = False
        desk.calculators = Mock(return_value=[desk.owned])
        desk.tick = Mock()
        q = desk.quartz
        q.kCGWindowListOptionOnScreenOnly, q.kCGWindowListExcludeDesktopElements = 1, 16
        row = {q.kCGWindowOwnerPID: 42, q.kCGWindowLayer: 0, q.kCGWindowNumber: 7,
               q.kCGWindowBounds: {"X": 25, "Width": 320, "Y": 36}}
        terminal = {q.kCGWindowOwnerPID: 51, q.kCGWindowLayer: 0, q.kCGWindowNumber: 8}
        q.CGWindowListCopyWindowInfo.return_value = [row, terminal]
        front = desk.workspace.frontmostApplication
        front.return_value = desk.owned

        def restore(_):
            front.return_value = desk.original
            q.CGWindowListCopyWindowInfo.return_value = [terminal, row]

        desk.original.activateWithOptions_.side_effect = restore
        return desk, row, terminal

    def test_cleanup_restores_original_before_quitting_verified_instance(self):
        desk, _, _ = self.window_fixture()
        self.assertTrue(desk.positioned(None))

        def quit_owned():
            self.assertIs(desk.workspace.frontmostApplication(), desk.original)
            desk.owned.isTerminated.return_value = True
            return True

        desk.owned.terminate.side_effect = quit_owned
        desk.cleanup()
        desk.owned.terminate.assert_called_once()
        desk.original.terminate.assert_not_called()

    def test_failed_launch_is_observed_without_adopting_the_process_or_logging_text(self):
        desk, _, terminal = self.window_fixture()
        candidate, desk.owned = desk.owned, None
        detail = "Could not verify Calculator in front. Private text"
        self.assertEqual(str(live.launch_failure(detail, desk)), "open_unverified_observed_visible_focused")
        desk.workspace.frontmostApplication.return_value = desk.original
        self.assertEqual(str(live.launch_failure("Private text", desk)), "open_unknown_observed_visible_unfocused")
        desk.quartz.CGWindowListCopyWindowInfo.return_value = [terminal]
        self.assertEqual(desk.launch_observation(), "not_visible_unfocused")
        desk.calculators.return_value = []
        self.assertEqual(desk.launch_observation(), "missing")
        desk.calculators.side_effect = RuntimeError("Private details")
        self.assertEqual(str(live.launch_failure(None, desk)), "open_unknown_observed_unknown")
        desk.cleanup()
        self.assertIsNone(desk.owned)
        candidate.terminate.assert_not_called()

    def test_frontmost_app_without_front_window_is_not_an_early_launch(self):
        desk, calculator, terminal = self.window_fixture()
        desk.quartz.CGWindowListCopyWindowInfo.return_value = [terminal, calculator]
        self.assertFalse(desk.positioned(None))
        self.assertIsNone(desk.window)
        desk.cleanup()
        desk.owned.terminate.assert_not_called()

    def test_focus_and_cleanup_fail_if_background_window_was_replaced(self):
        desk, calculator, _ = self.window_fixture()
        self.assertTrue(desk.positioned(None))
        desk.original.activateWithOptions_(2)
        calculator[desk.quartz.kCGWindowNumber] = 9
        for check in (desk.restore, desk.cleanup):
            with self.assertRaisesRegex(live.Failure, "window_replaced"):
                check()
        desk.owned.terminate.assert_not_called()

    def test_readback_pins_pid_window_and_position(self):
        desk, row, _ = self.window_fixture()
        q = desk.quartz
        self.assertTrue(desk.positioned("left"))
        self.assertFalse(desk.positioned("right"))
        row[q.kCGWindowBounds]["X"] = 720
        self.assertFalse(desk.positioned("right"))
        row[q.kCGWindowBounds]["X"] = 1120
        self.assertTrue(desk.positioned("top_right"))
        row[q.kCGWindowBounds]["Y"] = 300
        self.assertFalse(desk.positioned("top_right"))
        self.assertTrue(desk.positioned("right"))
        row[q.kCGWindowOwnerPID] = 99
        self.assertFalse(desk.positioned("right"))
        row.update({q.kCGWindowOwnerPID: 42, q.kCGWindowNumber: 8})
        with self.assertRaisesRegex(live.Failure, "window_replaced"):
            desk.positioned("right")

    def test_wrong_helper_mode_never_receives_input(self):
        ws = Mock()
        for changed in [dict(platform="linux"), dict(live=False), dict(remote=True), dict(voice=True),
                        dict(tasks=True), dict(tts=True), dict(agent=True)]:
            ws.recv.return_value = json.dumps({**READY, **changed})
            with self.assertRaisesRegex(live.Failure, "unexpected_session"):
                live.exercise(ws, Mock())
        ws.send.assert_not_called()

    def test_only_complete_verified_actions_can_advance(self):
        desk, ws = Mock(), Mock()
        desk.wait.side_effect = lambda predicate, reason: self.assertTrue(predicate())
        events = [READY]
        for index, kind in enumerate(["open_app", "snap_window", "focus_app", "snap_window", "snap_window"]):
            action = dict(kind=kind, app="calculator")
            if kind == "snap_window":
                action["layout"] = {1: "top_right", 3: "left", 4: "right"}[index]
            for status in ("running", "done"):
                detail = "Opened Calculator" if not index else "Focused Calculator"
                events.append(dict(type="action", action=action, early=index == 0, id=index+1,
                                   status=status, detail=detail))
            events.append(dict(type="reply", final=True))
        commands = []

        def record(raw):
            request = json.loads(raw)
            if request["final"] and request["text"] == "Open Calculator":
                desk.claim.assert_called_once()
                desk.positioned.assert_called_once_with(None)
            commands.append((request["text"], request["final"]))

        ws.send.side_effect = record
        ws.recv.side_effect = list(map(json.dumps, events))
        timings = live.exercise(ws, desk)
        self.assertEqual(set(timings), {"open_app", "top_right", "focus_app", "left", "right"})
        self.assertEqual(commands, [("Open Calculator", False), ("Open Calculator and", False),
                                    ("Open Calculator", True), ("Move it to the top right.", True),
                                    ("Focus Calculator", True),
                                    ("Move Calculator left", True), ("Move Calculator right", True)])
        desk.restore.assert_called_once()
        for failure in [dict(status="failed"), dict(early=False), dict(detail="Calculator is already in front"),
                        dict(action=dict(kind="open_app", app="terminal"))]:
            commands.clear()
            ws.recv.side_effect = list(map(json.dumps, [READY, events[1], {**events[2], **failure}]))
            with self.assertRaises(live.Failure):
                live.exercise(ws, desk)
            self.assertEqual(len(commands), 2)


if __name__ == "__main__":
    unittest.main()
