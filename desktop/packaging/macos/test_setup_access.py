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
        for value in ["27", None]:
            with patch.object(setup.voice, "selected_build", return_value=value):
                with self.assertRaises(setup.FAIL):
                    select_bundle()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()


select_bundle = setup.identify
if __name__ == "__main__":
    main()
