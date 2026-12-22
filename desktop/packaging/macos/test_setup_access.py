"""The setup shortcut acts on only the verified voice app and never requests grants."""
from pathlib import Path
from unittest import TestCase, main
from unittest.mock import patch, Mock

import setup_access as setup


class SetupTests(TestCase):
    def setUp(self):
        self.bundle = Path("/private/testing/Mac Build 28/Realtime Desktop.app")
        self.installed = Path("/private/testhome/Applications/Realtime Desktop.app")
        self.expected = self.bundle, ("28", (1,))
        for obj, key, result in [
            (setup.sys, "platform", "darwin"),
            (setup.sys, "stdin", None),
            (setup.platform, "mac_ver", Mock(return_value=("27.2",))),
            (setup, "identify", Mock(return_value=self.expected)),
            (setup, "print", Mock()),
            (setup, "probe", Mock()),
            (setup.voice, "installed_bundle", Mock(return_value=self.installed)),
            (setup.voice, "bind_installed", Mock(return_value=(self.installed, ("40", (1,))))),
            (setup.voice, "unbind_installed", Mock()),
            (setup.voice, "running_copies", Mock(return_value=None)),
            (setup.voice, "local_tool", Mock(return_value=Mock(returncode=0))),
        ]:
            change = patch.object(obj, key, result, create=True)
            change.start()
            self.addCleanup(change.stop)

    def answers(self, app=False, helper=False, screen=False, build="28"):
        setup.probe.side_effect = [
            f"Build {build} | Accessibility {'allowed' if app else 'needed'} | Helper {'passed' if helper else 'unavailable'}\n".encode(),
            f"Build {build} | Screen Recording {'allowed' if screen else 'needed'}\n".encode()
        ]

    def messages(self):
        return "\n".join(str(call.args[0]) for call in setup.print.call_args_list)

    def test_verified_build_command_only_selects_an_explicit_number_without_launching(self):
        with patch("verified_build.select", return_value="Selected Build 42") as select:
            for extra in ([], ["0"], ["028"], ["42", "28"], ["--check-only"], ["42/../"], ["42\n"]):
                with self.assertRaises(setup.FAIL):
                    setup.main(["--use-verified", *extra])
            with patch.object(setup.sys, "platform", "linux"), self.assertRaises(setup.FAIL):
                setup.main(["--use-verified", "42"])
            select.assert_not_called()
            self.assertEqual(setup.main(["--use-verified", "42"]), 0)
            select.assert_called_once_with("42")
        self.assertIn("Selected Build 42", self.messages())
        self.assertIn("permissions are unchanged", self.messages())
        self.assertIn("--check-only", self.messages())
        setup.identify.assert_not_called()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_installed_pin_requires_exclusive_command_and_never_launches(self):
        for flag in ("--use-installed", "--use-development"):
            for extra in ("--check-only", "--reveal", "--compare-running", flag, "/other.app"):
                with self.assertRaises(setup.FAIL):
                    setup.main([flag, extra])
        with patch.object(setup.sys, "platform", "linux"):
            for flag in ("--use-installed", "--use-development"):
                with self.assertRaises(setup.FAIL):
                    setup.main([flag])
        setup.voice.bind_installed.assert_not_called()
        self.assertEqual(setup.main(["--use-installed"]), 0)
        setup.voice.bind_installed.assert_called_once_with()
        setup.voice.unbind_installed.assert_not_called()
        for text in ("Build 40", str(self.installed), "--check-only", "--use-development",
                     "Permissions are unchanged"):
            self.assertIn(text, self.messages())
        setup.identify.assert_not_called()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_tested_shortcut_only_probes_the_selected_build_and_opens_window_access(self):
        build = setup.TESTED_BUILD
        from verified_build import ARCHIVES
        self.assertIn(build, ARCHIVES)
        bundle = setup.voice.DIST / f"Mac Build {build}/Realtime Desktop.app"
        setup.identify.return_value = bundle, (build, (1,))
        with patch("verified_build.select", return_value="Selected") as choose:
            self.answers(build=build)
            self.assertEqual(setup.main(["--setup-tested"]), 0)
            choose.assert_called_once_with(build)
            self.assertEqual(setup.probe.call_count, 1)
            self.assertEqual([c.args[0] for c in setup.voice.local_tool.call_args_list], [
                ["/usr/bin/open", "-R", str(bundle)],
                ["/usr/bin/open", setup.BASE + "Accessibility"],
            ])
            self.assertNotIn("Screen Recording", self.messages())
            setup.voice.local_tool.reset_mock()
            self.answers(app=True, helper=True, build=build)
            self.assertEqual(setup.main(["--setup-tested"]), 0)
            self.assertIn("Window control passed", self.messages())
            setup.voice.local_tool.assert_not_called()

    def test_tested_shortcut_refuses_a_changed_selection_or_failed_extraction(self):
        with patch("verified_build.select", side_effect=setup.FAIL("bad archive")):
            with self.assertRaisesRegex(setup.FAIL, "bad archive"):
                setup.main(["--setup-tested"])
        setup.identify.assert_not_called()
        with patch("verified_build.select", return_value="Selected"):
            with self.assertRaisesRegex(setup.FAIL, "changed"):
                setup.main(["--setup-tested"])
            with self.assertRaises(setup.FAIL):
                setup.main(["--setup-tested", "--reveal"])
        setup.voice.local_tool.assert_not_called()
        setup.probe.assert_not_called()

    def test_missing_or_unverified_install_never_falls_back_or_displays_untrusted_paths(self):
        for error in (FileNotFoundError("/private/untrusted"), setup.FAIL("/private/untrusted")):
            setup.voice.bind_installed.side_effect = error
            with self.assertRaises(setup.FAIL) as failure:
                setup.main(["--use-installed"])
            self.assertIn("~/Applications/Realtime Desktop.app", str(failure.exception))
            self.assertIn("--use-development", str(failure.exception))
            self.assertNotIn("untrusted", str(failure.exception))
        setup.voice.bind_installed.side_effect = None
        setup.voice.bind_installed.return_value = (self.bundle, ("40", (1,)))
        with self.assertRaisesRegex(setup.FAIL, "changed"):
            setup.main(["--use-installed"])
        setup.voice.unbind_installed.assert_not_called()
        setup.print.assert_not_called()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_explicit_development_restores_numbered_or_root_without_opening(self):
        for number, folder in (("28", "Mac Build 28"), (None, "")):
            bundle = setup.voice.DIST / folder / "Realtime Desktop.app"
            setup.print.reset_mock()
            with patch.object(setup.voice, "selected_build", return_value=number), \
                    patch.object(setup.voice, "selected_bundle", return_value=bundle) as selected:
                self.assertEqual(setup.main(["--use-development"]), 0)
                selected.assert_called_once_with(number)
            self.assertIn(str(bundle), self.messages())
            self.assertIn("Build 28" if number else "root dist app", self.messages())
        self.assertEqual(setup.voice.unbind_installed.call_count, 2)
        setup.voice.bind_installed.assert_not_called()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_identify_uses_verified_installed_selection_without_trusting_same_build_elsewhere(self):
        app = self.installed / "Contents/MacOS/RealtimeDesktop"
        with patch.object(setup.voice.connect, "APP", self.bundle), \
                patch.object(setup.voice, "selected_build", return_value="40"), \
                patch.object(setup.voice, "selected_bundle", return_value=self.installed) as selected, \
                patch.object(setup.voice, "app_identity", return_value=("40", (1,))) as verify:
            self.assertEqual(select_bundle(), (self.installed, ("40", (1,))))
            self.assertEqual(setup.voice.connect.APP, app)
            selected.assert_called_once_with("40")
            verify.assert_called_once_with(app)
            verify.return_value = ("41", (2,))
            with self.assertRaisesRegex(setup.FAIL, "changed"):
                select_bundle()
            selected.return_value = Path("/private/untrusted/Realtime Desktop.app")
            verify.reset_mock()
            with self.assertRaisesRegex(setup.FAIL, "changed"):
                select_bundle()
            verify.assert_not_called()
        setup.voice.bind_installed.assert_not_called()
        setup.voice.unbind_installed.assert_not_called()
        setup.probe.assert_not_called()

    def test_installed_reveal_and_guide_use_applications_even_with_same_number_in_dist(self):
        setup.identify.return_value = (self.installed, ("40", (1,)))
        self.assertEqual(setup.main(["--reveal"]), 0)
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_called_once_with(["/usr/bin/open", "-R", str(self.installed)])
        setup.voice.local_tool.reset_mock()
        self.answers(build="40")
        self.assertEqual(setup.main([]), 0)
        self.assertEqual([call.args[0] for call in setup.voice.local_tool.call_args_list], [
            ["/usr/bin/open", "-R", str(self.installed)], ["/usr/bin/open", setup.BASE + "Accessibility"],
        ])
        self.assertIn(str(self.installed), self.messages())
        self.assertNotIn("Mac Build 40", self.messages())
        self.answers(build="40")
        summary = "\n".join(setup.voice_summary(self.installed, "40", True))
        for text in ("~/Applications/Realtime Desktop.app", str(self.installed), "--reveal"):
            self.assertIn(text, summary)
        setup.voice.bind_installed.assert_not_called()
        setup.voice.unbind_installed.assert_not_called()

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
        self.assertIn("highlighted Realtime Desktop.app from Mac Build 28", self.messages())
        setup.voice.running_copies.assert_not_called()

    def test_reveal_shortcut_is_fixed_and_never_forwards_arguments(self):
        shortcut = Path(__file__).resolve().parents[2] / "Show Selected Voice App.command"
        self.assertTrue(shortcut.stat().st_mode & 0o100)
        self.assertEqual(shortcut.read_text().splitlines(), [
            "#!/bin/bash", "set -eu", 'cd "$(dirname "$0")"',
            "export PATH=/usr/bin:/bin:/usr/sbin:/sbin",
            "exec /usr/bin/python3 -EsB packaging/macos/setup_access.py --reveal",
        ])

    def test_reveal_needs_no_screen_api_on_macos_13(self):
        setup.platform.mac_ver.return_value = ("12.6",)
        with self.assertRaisesRegex(setup.FAIL, "macOS 13"):
            setup.main(["--reveal"])
        setup.platform.mac_ver.return_value = ("13.1",)
        with self.assertRaisesRegex(setup.FAIL, "macOS 14"):
            setup.main(["--check-only"])
        setup.identify.assert_not_called()
        self.assertEqual(setup.main(["--reveal"]), 0)
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_called_once_with(["/usr/bin/open", "-R", str(self.bundle)])
        self.assertIn("Accessibility", self.messages())

    def test_guide_reveals_only_the_selected_copy_and_rechecks_after_drag(self):
        setup.identify.return_value = self.installed, ("40", (1,))
        setup.probe.side_effect = [
            b"Build 40 | Accessibility needed | Helper unavailable\n",
            b"Build 40 | Accessibility allowed | Helper passed\n",
        ]
        with patch("verified_build.select") as choose, \
                patch.object(setup.sys, "stdin", Mock(isatty=lambda: True)), \
                patch.object(setup.sys, "stdout", Mock(isatty=lambda: True)), \
                patch("builtins.input", side_effect=["f", ""]) as answer:
            self.assertEqual(setup.main(["--guide"]), 0)
            self.assertIn("Finder again", answer.call_args_list[0].args[0])
            choose.assert_not_called()
        setup.voice.bind_installed.assert_not_called()
        setup.voice.unbind_installed.assert_not_called()
        self.assertEqual([c.args for c in setup.probe.call_args_list],
                         [(self.installed, "--check-access")] * 2)
        reveal = ["/usr/bin/open", "-R", str(self.installed)]
        self.assertEqual([c.args[0] for c in setup.voice.local_tool.call_args_list], [
            reveal, ["/usr/bin/open", setup.BASE + "Accessibility"], reveal])
        for text in ("beside Finder", "Drag the highlighted Realtime Desktop.app icon",
                     "Device Control and Data Access", "Shift-Command-G", str(self.installed),
                     "Window control passed for Build 40"):
            self.assertIn(text, self.messages())
        self.assertNotIn("Mac Build 40", self.messages())
        self.assertNotIn("Screen Recording", self.messages())
        self.assertIn("Enable live desktop control for this session", self.messages())
        self.assertNotIn("select Live control", self.messages())

    def test_guide_stops_if_copy_changes_before_or_during_reveal(self):
        for original_count, expected_calls in [(2, 0), (3, 1)]:
            setup.identify.side_effect = [self.expected] * original_count + [(self.bundle, ("28", (2,)))]
            self.answers()
            setup.voice.local_tool.reset_mock()
            with self.assertRaisesRegex(setup.FAIL, "changed"):
                setup.main(["--guide"])
            self.assertEqual(setup.voice.local_tool.call_count, expected_calls)
            self.assertNotIn("Drag the highlighted", self.messages())

    def test_guide_never_requests_another_grant_if_app_already_allowed(self):
        setup.platform.mac_ver.return_value = ("13.5",)
        for flag in ("--check-only", "--setup-tested", "--use-installed", "--reveal"):
            with self.assertRaises(setup.FAIL):
                setup.main(["--guide", flag])
        setup.identify.assert_not_called()
        for helper, expected in [(True, 0), (False, 1)]:
            self.answers(app=True, helper=helper)
            setup.probe.reset_mock()
            self.assertEqual(setup.main(["--guide"]), expected)
            setup.probe.assert_called_once_with(self.bundle, "--check-access")
        self.assertIn("Accessibility · Allowed", self.messages())
        self.assertIn("Check setup", self.messages())
        setup.voice.local_tool.assert_not_called()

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

    def test_interactive_return_rechecks_only_window_access_and_never_opens_another_pane(self):
        for result, receipt, expected in [
                (0, "allowed | Helper passed", "Window control passed for Build 28"),
                (1, "needed | Helper unavailable", "Build 28 still needs access"),
                (1, "allowed | Helper unavailable", "the desktop helper failed")]:
            self.answers()
            setup.probe.side_effect = [
                *setup.probe.side_effect,
                f"Build 28 | Accessibility {receipt}\n".encode()]
            setup.print.reset_mock()
            setup.probe.reset_mock()
            setup.voice.local_tool.reset_mock()
            with patch.object(setup.sys, "stdin", Mock(isatty=lambda: True)), \
                    patch.object(setup.sys, "stdout", Mock(isatty=lambda: True)), \
                    patch("builtins.input", return_value="") as answer:
                self.assertEqual(setup.main([]), result)
            answer.assert_called_once()
            self.assertEqual(setup.probe.call_count, 3)
            setup.probe.assert_called_with(self.bundle, "--check-access")
            self.assertEqual(setup.voice.local_tool.call_count, 2)
            self.assertIn(expected.lower(), self.messages().lower())

    def test_recheck_cancels_on_input_and_rejects_replacement_before_or_after_probe(self):
        wrong = self.bundle, ("28", (2,))
        with patch.object(setup.sys, "stdin", Mock(isatty=lambda: True)), \
                patch.object(setup.sys, "stdout", Mock(isatty=lambda: True)), \
                patch("builtins.input", side_effect=["q", EOFError(), KeyboardInterrupt(), "", ""]):
            for _ in range(3):
                self.assertEqual(setup.recheck_window_access(*self.expected, "Accessibility"), 0)
            setup.identify.assert_not_called()
            setup.identify.side_effect = [wrong, self.expected, wrong]
            self.answers(True, True)
            for _ in range(2):
                with self.assertRaisesRegex(setup.FAIL, "changed"):
                    setup.recheck_window_access(*self.expected, "Accessibility")
            setup.probe.assert_called_once_with(self.bundle, "--check-access")
            self.assertNotIn("Window control passed", self.messages())
            setup.voice.local_tool.assert_not_called()

    def test_direct_status_never_starts_a_session_on_an_older_launcher(self):
        for build in ("22", "27", "", "changed"):
            with self.assertRaises(setup.FAIL):
                setup.status(self.bundle, build)
        setup.probe.assert_not_called()

    def test_check_only_names_one_next_pane_and_the_exact_selected_app(self):
        for version, control, pane in [
            ("27.2", False, "Device Control and Data Access"),
            ("15.5", False, "Accessibility"),
            ("27.2", True, "Screen & System Audio Recording"),
        ]:
            with self.subTest(version=version, pane=pane):
                setup.print.reset_mock()
                setup.platform.mac_ver.return_value = (version,)
                self.answers(control, control, False)
                self.assertEqual(setup.main(["--check-only"]), 1)
                output = self.messages()
                self.assertEqual(output.count("System Settings → Privacy & Security →"), 1)
                for text in (f"System Settings → Privacy & Security → {pane}.",
                             "Realtime Desktop.app from Build 28", "Shift-Command-G",
                             str(self.bundle), "--reveal"):
                    self.assertIn(text, output)
                self.assertEqual("select Realtime Desktop, click −" in output, not control)
                self.assertIn("review screenshots" if control else "move windows", output)
                setup.voice.local_tool.assert_not_called()

    def test_helper_only_failure_does_not_send_user_to_an_unrelated_permission(self):
        self.answers(True, False, False)
        self.assertEqual(setup.main(["--check-only"]), 1)
        self.answers(True, False, False)
        preflight = "\n".join(setup.voice_summary(self.bundle, "28", True))
        for text in (self.messages(), preflight):
            self.assertIn("already has app access", text)
            self.assertIn("Check setup", text)
            self.assertNotIn("System Settings →", text)
            self.assertNotIn("turn on its switch", text)
        setup.voice.local_tool.assert_not_called()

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
        self.assertEqual(diagnostic.count("System Settings → Privacy & Security →"), 1)
        self.assertIn("Privacy & Security → Device Control and Data Access.", diagnostic)
        self.assertIn("Shift-Command-G", diagnostic)
        self.assertIn("--reveal", diagnostic)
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

    def test_voice_window_control_instructions_require_both_grants_and_the_same_launch_route(self):
        for build in ("43", "51"):
            bundle = setup.voice.DIST / f"Mac Build {build}/Realtime Desktop.app"
            for app, helper, bridge in ((True, True, True), (True, False, True),
                                        (False, False, True), (True, True, False)):
                with self.subTest(build=build, app=app, helper=helper, bridge=bridge):
                    self.answers(app, helper, False, build)
                    text = "\n".join(setup.voice_summary(bundle, build, bridge))
                    self.assertEqual(setup.window_step(build) in text, app and helper and bridge)
                    self.assertEqual("Optional for vision" in text, app and helper)
                    if app and helper and bridge:
                        self.assertLess(text.index("For window placement"), text.index("Optional for vision"))
                        self.assertEqual("clear Launch only" in text, build == "43")
                        self.assertEqual("select Live control" in text, build == "51")
        setup.voice.local_tool.assert_not_called()

    def test_voice_missing_control_guides_to_only_the_verified_location(self):
        numbered = setup.voice.DIST / "Mac Build 43/Realtime Desktop.app"
        for app, source, other in ((numbered, "dist/Mac Build 43", setup.INSTALLED),
                                   (self.installed, setup.INSTALLED, "Mac Build 43")):
            self.answers(build="43")
            text = "\n".join(setup.voice_summary(app, "43", True))
            for word in (source, str(app), "Window control unavailable", "Preview works",
                         "Launch only", "Session settings", "Neither mode can move windows",
                         "A switch for another copy may not apply", "Device Control and Data Access"):
                self.assertIn(word, text)
            self.assertLess(text.index("Launch only"), text.index("System Settings"))
            self.assertNotIn(other, text)
            self.assertNotIn("Window control ready", text)
        setup.voice.bind_installed.assert_not_called()
        setup.voice.unbind_installed.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_voice_summary_unknown_on_timeouts_or_wrong_receipt_never_leaks_diagnostics(self):
        for result in [b"private", setup.subprocess.TimeoutExpired("private", 10), OSError("private")]:
            setup.probe.side_effect = [result]
            text = "\n".join(setup.voice_summary(self.bundle, "28", False))
            self.assertIn("unknown", text)
            self.assertIn("Launch only", text)
            self.assertNotIn("private", text)
            self.assertNotIn("ready", text)

    def test_old_or_missing_marker_never_probes_an_unsupported_app(self):
        for value in ["22", "27", None]:
            with patch.object(setup.voice, "selected_build", return_value=value):
                with self.assertRaisesRegex(setup.FAIL, f"Build {value}" if value else "dist/Realtime Desktop.app"):
                    select_bundle()
        setup.probe.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def running(self, *entries):
        root = self.bundle.parents[1]
        records = {}
        for pid, directory, number in entries:
            if number is None:
                records[pid] = None
                continue
            app = root / directory / "Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"
            records[pid] = setup.voice.RunningCopy(pid, app, number, 100)
        for key, value in (
            ("DIST", root),
            ("running_pids", Mock(return_value=tuple(records))),
            ("running_build", Mock(side_effect=records.get)),
            ("running_identity", Mock(return_value=("verified", (1,)))),
        ):
            change = patch.object(setup.voice, key, value)
            change.start()
            self.addCleanup(change.stop)

    def test_compare_distinguishes_two_running_22_paths_without_probing_old_screen_flags(self):
        self.running((112, "", "22"), (113, "Mac Build 22", "22"), (114, "", "22"),
                     (115, "Mac Build 28", "28"), (116, "Mac Build 21", "21"))
        self.answers()
        setup.probe.side_effect = [
            *setup.probe.side_effect,
            b"Build 22 | Accessibility allowed | Helper passed\n",
            b"Build 22 | Accessibility needed | Helper unavailable\n",
        ]
        original = setup.voice.connect.APP
        with patch.object(setup.voice, "create") as create, patch.object(setup, "reveal") as reveal:
            self.assertEqual(setup.main(["--compare-running"]), 0)
            create.assert_not_called()
            reveal.assert_not_called()
        root = setup.voice.DIST
        self.assertEqual([call.args for call in setup.probe.call_args_list], [
            (self.bundle, "--check-access"), (self.bundle, "--check-screen-access"),
            (root / "Realtime Desktop.app", "--check-access"),
            (root / "Mac Build 22/Realtime Desktop.app", "--check-access"),
        ])
        output = self.messages()
        for text in ("Selected for Try Realtime Voice · Build 28", "PID 112 · Build 22 · dist/Realtime Desktop.app",
                     "PID 113 · Build 22 · dist/Mac Build 22/Realtime Desktop.app",
                     "Accessibility allowed · Helper passed · Screen Recording not checked",
                     "same copy already checked", "PID 115 · Build 28 · selected copy",
                     "too old", "To replace its access", "--reveal", "Terminal", "unchanged",
                     "Device Control and Data Access"):
            self.assertIn(text, output)
        self.assertNotIn("/private/", output)
        self.assertIn("Build 22 at dist/Realtime Desktop.app already has access under "
                      "Device Control and Data Access.", output)
        self.assertNotIn("Keep its grant", output)
        self.assertIn("select Realtime Desktop, click −", output)
        self.assertIn("Add Realtime Desktop.app from Build 28", output)
        self.assertIn("Finder · dist/Mac Build 28/Realtime Desktop.app", output)
        self.assertNotIn("To review screenshots", output)
        self.assertNotIn("For window placement", output)
        self.assertEqual(setup.voice.connect.APP, original)
        setup.voice.local_tool.assert_not_called()

    def test_compare_granted_copy_shows_its_actual_mode_controls_even_when_screen_is_off(self):
        for build in ("43", "48", "50"):
            with self.subTest(build=build):
                self.running((123, f"Mac Build {build}", build))
                bundle = setup.voice.DIST / f"Mac Build {build}/Realtime Desktop.app"
                setup.identify.return_value = bundle, (build, (1,))
                setup.print.reset_mock()
                self.answers(True, True, False, build)
                self.assertEqual(setup.main(["--compare-running"]), 0)
                output = self.messages()
                for part in ("selected copy", f"For window placement in Build {build}",
                             "Apply and restart", "No screen capture permission is needed",
                             "To review screenshots", "Show Selected Voice App.command"):
                    self.assertIn(part, output)
                self.assertEqual("select Live control" in output, int(build) >= 48)
                self.assertEqual("clear Launch only" in output, int(build) < 48)
                self.assertEqual("Enable live desktop control for this session" in output, int(build) < 48)
        setup.voice.local_tool.assert_not_called()

    def test_same_number_different_copy_has_screen_grant_only(self):
        self.running((144, "", "28"))
        self.answers(True, True, False)
        setup.probe.side_effect = [
            *setup.probe.side_effect,
            b"Build 28 | Accessibility needed | Helper unavailable\n",
            b"Build 28 | Screen Recording allowed\n",
        ]
        self.assertEqual(setup.main(["--compare-running"]), 0)
        output = self.messages()
        for text in ("Build 28 at dist/Realtime Desktop.app already has access under "
                     "Screen & System Audio Recording. Keep its grant.",
                     "System Settings → Privacy & Security → Screen & System Audio Recording.",
                     "Finder · dist/Mac Build 28/Realtime Desktop.app", "--reveal"):
            self.assertIn(text, output)
        self.assertNotIn("To move windows", output)
        self.assertNotIn("/private/", output)
        setup.voice.local_tool.assert_not_called()

    def test_comparison_disambiguates_installed_and_numbered_even_when_versions_match(self):
        self.running()
        numbered = setup.voice.DIST / "Mac Build 40/Realtime Desktop.app"
        for selected, other, selected_text, other_text in (
            (self.installed, numbered, setup.INSTALLED, "dist/Mac Build 40/Realtime Desktop.app"),
            (numbered, self.installed, "dist/Mac Build 40/Realtime Desktop.app", setup.INSTALLED),
        ):
            setup.print.reset_mock()
            setup.identify.return_value = (selected, ("40", (1,)))
            setup.voice.running_pids.return_value = (111, 112)
            records = {pid: setup.voice.RunningCopy(pid, bundle / "Contents/MacOS/RealtimeDesktop",
                                                    "40", 100)
                       for pid, bundle in ((111, selected), (112, other))}
            setup.voice.running_build.side_effect = records.get
            setup.probe.reset_mock()
            self.answers(build="40")
            setup.probe.side_effect = [
                *setup.probe.side_effect,
                b"Build 40 | Accessibility allowed | Helper passed\n",
                b"Build 40 | Screen Recording allowed\n",
            ]
            self.assertEqual(setup.main(["--compare-running"]), 0)
            self.assertEqual([call.args[0] for call in setup.probe.call_args_list],
                             [selected, selected, other, other])
            text = self.messages()
            self.assertIn("PID 111 · Build 40 · selected copy", text)
            self.assertIn(f"Build 40 at {other_text} already has access", text)
            self.assertIn(f"Drag this exact copy from Finder · {selected_text}", text)
            self.assertNotIn("/private/", text)
        setup.voice.bind_installed.assert_not_called()
        setup.voice.unbind_installed.assert_not_called()
        setup.voice.local_tool.assert_not_called()

    def test_older_grant_is_not_evidence_of_screen_access(self):
        self.running((112, "", "22"))
        self.answers(True, True, False)
        setup.probe.side_effect = [
            *setup.probe.side_effect,
            b"Build 22 | Accessibility allowed | Helper passed\n",
        ]
        self.assertEqual(setup.main(["--compare-running"]), 0)
        self.assertNotIn("Keep its grant", self.messages())
        self.assertIn("To review screenshots", self.messages())
        self.assertEqual(setup.probe.call_count, 3)
        setup.voice.local_tool.assert_not_called()

    def test_comparison_unknown_or_replaced_copy_never_gets_a_positive_report(self):
        self.running((145, "", None), (146, "", "29"), (147, "Mac Build 33", "33"))
        self.answers()
        setup.probe.side_effect = [
            *setup.probe.side_effect,
            b"Build 33 | Accessibility allowed | Helper passed\n",
        ]
        setup.voice.running_identity.side_effect = [setup.FAIL("secret"), ("33", (1,)), ("33", (2,))]
        self.assertEqual(setup.main(["--compare-running"]), 1)
        self.assertEqual(setup.probe.call_count, 3)
        self.assertEqual(setup.probe.call_args.args[1], "--check-access")
        output = self.messages()
        for pid in (145, 146, 147):
            self.assertIn(f"PID {pid} · Unable to verify", output)
        for text in ("Accessibility allowed", "Keep its grant", "secret"):
            self.assertNotIn(text, output)

    def test_helper_failure_does_not_suggest_regranting_app_access(self):
        self.running((144, "", "22"))
        self.answers(True, False, True)
        setup.probe.side_effect = [
            *setup.probe.side_effect,
            b"Build 22 | Accessibility allowed | Helper passed\n",
        ]
        self.assertEqual(setup.main(["--compare-running"]), 0)
        self.assertIn("already has app access", self.messages())
        self.assertNotIn("To authorize", self.messages())

    def test_comparison_validates_modern_screen_probe_and_fails_on_wrong_build(self):
        self.running((144, "Mac Build 33", "33"))
        self.answers(True, True, True)
        setup.probe.side_effect = [
            *setup.probe.side_effect,
            b"Build 33 | Accessibility allowed | Helper passed\n",
            b"Build 34 | Screen Recording allowed\n",
        ]
        self.assertEqual(setup.main(["--compare-running"]), 1)
        self.assertEqual(setup.probe.call_args.args,
                         (setup.voice.DIST / "Mac Build 33/Realtime Desktop.app", "--check-screen-access"))
        self.assertIn("PID 144 · Unable to verify", self.messages())

    def test_comparison_rechecks_selection_before_running_a_second_flag(self):
        self.running()
        self.answers(True, True, True)
        setup.identify.side_effect = [self.expected, self.expected, (self.bundle, ("28", (2,)))]
        with self.assertRaisesRegex(setup.FAIL, "changed"):
            setup.main(["--compare-running"])
        setup.probe.assert_called_once_with(self.bundle, "--check-access")

    def test_comparison_requires_explicit_exclusive_flag_and_bounded_process_list(self):
        self.running()
        for arg in ("--check-only", "--reveal", "22"):
            with self.assertRaises(setup.FAIL):
                setup.main(["--compare-running", arg])
        setup.voice.running_pids.return_value = None
        with self.assertRaises(setup.FAIL):
            setup.main(["--compare-running"])
        setup.probe.assert_not_called()
        setup.voice.running_pids.return_value = ()
        setup.platform.mac_ver.return_value = ("13.6",)
        self.answers(True, True)
        self.assertEqual(setup.main(["--compare-running"]), 0)
        setup.probe.assert_called_once_with(self.bundle, "--check-access")
        self.assertIn("No running Realtime Desktop copies", self.messages())


select_bundle = setup.identify
if __name__ == "__main__":
    main()
