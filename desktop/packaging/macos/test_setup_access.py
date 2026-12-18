"""The setup shortcut acts on only the verified voice app and never requests grants."""
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch, Mock

import setup_access as setup


class SetupTests(TestCase):
    def setUp(self):
        self.bundle = Path("/private/testing/Mac Build 28/Realtime Desktop.app")
        self.expected = self.bundle, ("28", (1,))
        for obj, key, result in [
            (setup.sys, "platform", "darwin"),
            (setup.platform, "mac_ver", Mock(return_value=("27.2",))),
            (setup, "identify", Mock(return_value=self.expected)),
            (setup, "print", Mock()),
            (setup, "probe", Mock()),
            (setup.voice, "running_copies", Mock(return_value=None)),
            (setup.voice, "local_tool", Mock(return_value=Mock(returncode=0))),
        ]:
            change = patch.object(obj, key, result, create=True)
            change.start()
            self.addCleanup(change.stop)

    def answers(self, app=False, helper=False, screen=False, build="28"):
        setup.probe.side_effect = [
            f"Build {build} | Accessibility {'allowed' if app else 'needed'} | Helper {'passed' if helper else 'unavailable'}\n".encode(),
            f"Build 28 | Screen Recording {'allowed' if screen else 'needed'}\n".encode()
        ]

    def messages(self):
        return "\n".join(str(call.args[0]) for call in setup.print.call_args_list)

    def test_selected_build_is_distinct_from_running_builds_without_opening_them(self):
        setup.voice.running_copies.return_value = "Running now · Build 22 (PID 56), Build 28 (PID 60, selected copy)"
        self.answers()
        with patch.object(setup.voice, "create") as create, patch.object(setup.voice.connect, "main") as connect:
            self.assertEqual(setup.guide(True), 1)
            create.assert_not_called()
            connect.assert_not_called()
        setup.voice.running_copies.assert_called_once_with("28")
        self.assertEqual([call.args for call in setup.probe.call_args_list], [
            (self.bundle, "--check-access"), (self.bundle, "--check-screen-access"),
        ])
        setup.voice.local_tool.assert_not_called()
        messages = self.messages()
        for word in ("Selected for Try Realtime Voice · Build 28", str(self.bundle),
                     "Build 22 (PID 56)", "PID 60, selected copy", "Activity Monitor",
                     "Global Stop", "Finder access for Build 28 only", "Device Control and Data Access · Needed",
                     "another build", "--reveal"):
            self.assertIn(word, messages)
        self.assertNotIn("passed for Build 22", messages)

    def test_reveal_selects_exact_signed_path_without_any_other_launch(self):
        setup.voice.running_copies.return_value = "Running now · Build 22 (PID 56)"
        self.assertEqual(setup.guide(False, reveal_only=True), 0)
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_called_once_with(["/usr/bin/open", "-R", str(self.bundle)])
        self.assertIn("unchanged", self.messages())

    def test_reveal_fails_on_changed_identity_or_conflicting_flags(self):
        setup.identify.side_effect = [self.expected, (self.bundle, ("28", (2,)))]
        with self.assertRaisesRegex(setup.FAIL, "changed"):
            setup.guide(False, reveal_only=True)
        with self.assertRaises(setup.FAIL):
            setup.guide(True, reveal_only=True)
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_unknown_process_list_never_infers_access_or_displays_diagnostics(self):
        setup.voice.running_copies.side_effect = setup.FAIL("secret")
        self.answers(True, True, True)
        self.assertEqual(setup.guide(True), 0)
        messages = self.messages()
        for text in ("Running copies unknown", "Finder access passed for Build 28", "Terminal", "Check setup"):
            self.assertIn(text, messages)
        for text in ("secret", "No Realtime Desktop copies found"):
            self.assertNotIn(text, messages)
        setup.voice.local_tool.assert_not_called()

    def test_one_pane_at_a_time(self):
        for access, pane in [(False, "Accessibility"), (True, "ScreenCapture")]:
            setup.voice.local_tool.reset_mock()
            self.answers(access, access)
            self.assertEqual(setup.guide(False), 0)
            self.assertEqual([call.args[0] for call in setup.voice.local_tool.call_args_list], [
                ["/usr/bin/open", "-R", str(self.bundle)], ["/usr/bin/open", setup.BASE + pane],
            ])
            messages = "\n".join(str(call.args[0]) for call in setup.print.call_args_list)
            for word in (str(self.bundle), "Mac Build 28", "Realtime Desktop.app", "Shift-Command-G"):
                self.assertIn(word, messages)

    def test_direct_status_never_starts_a_session_on_an_older_launcher(self):
        for build in ("22", "27", "", "changed"):
            with self.assertRaises(setup.FAIL):
                setup.status(self.bundle, build)
        setup.probe.assert_not_called()

    def test_check_only_ready_or_unavailable_helper_never_opens_settings(self):
        for flags, check, expected in [
            ((True, True, True), False, 0), ((True, True, True), True, 0),
            ((True, False, False), False, 1), ((False, False, False), True, 1),
        ]:
            self.answers(*flags)
            self.assertEqual(setup.guide(check), expected)
        setup.voice.local_tool.assert_not_called()

    def test_wrong_build_changed_identity_or_malformed_output(self):
        self.answers(build="29")
        with self.assertRaises(setup.FAIL):
            setup.guide(False)
        setup.probe.side_effect = [b"", b""]
        with self.assertRaises(setup.FAIL):
            setup.guide(False)
        self.answers()
        setup.identify.side_effect = [self.expected, (self.bundle, ("28", (2,)))]
        with self.assertRaises(setup.FAIL):
            setup.guide(False)
        setup.voice.local_tool.assert_not_called()

    def test_voice_summary_uses_only_supported_queries_and_distinguishes_launch_routes(self):
        self.answers()
        diagnostic = "\n".join(setup.voice_summary(self.bundle, "28", False))
        for word in ("Device Control and Data Access", "Screen & System Audio Recording",
                     "Terminal", str(self.bundle), "Preview works"):
            self.assertIn(word, diagnostic)
        self.answers(True, True, True)
        ready = "\n".join(setup.voice_summary(self.bundle, "28", True))
        self.assertIn("Window control ready", ready)
        self.assertNotIn("Terminal", ready)
        self.assertNotIn(str(self.bundle), ready)
        setup.probe.reset_mock()
        self.assertIn("Check setup", setup.voice_summary(self.bundle, "27", False)[0])
        setup.probe.assert_not_called()
        setup.platform.mac_ver.return_value = ("13.5",)
        self.answers(True, False, False)
        older = "\n".join(setup.voice_summary(self.bundle, "28", True))
        setup.probe.assert_called_once_with(self.bundle, "--check-access")
        self.assertIn("macOS 14", older)
        self.assertIn("helper failed", older)
        setup.voice.local_tool.assert_not_called()

    def test_voice_summary_unknown_on_timeouts_or_wrong_receipt_never_leaks_diagnostics(self):
        for result in [b"private", setup.subprocess.TimeoutExpired("private", 10), OSError("private")]:
            setup.probe.side_effect = [result]
            text = "\n".join(setup.voice_summary(self.bundle, "28", False))
            self.assertIn("unknown", text)
            self.assertNotIn("private", text)
            self.assertNotIn("ready", text)

    def test_old_or_missing_marker_never_probes_an_unsupported_app(self):
        for value in ["22", "27", None]:
            with patch.object(setup.voice, "selected_build", return_value=value):
                with self.assertRaisesRegex(setup.FAIL, f"Build {value}" if value else "dist/Realtime Desktop.app"):
                    select_bundle()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()


select_bundle = setup.identify
if __name__ == "__main__":
    main()
