"""Offline voice shortcut tests. No real apps, keyboard events, SDK or sandboxes."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import plistlib
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
import zipfile
from unittest.mock import Mock, patch

import try_voice as voice
import voice_starter as starter


class Trial(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.sandbox = "a" * 24
        self.create = self.stub(voice, "create", self.sandbox)
        self.archive = self.stub(voice, "verified_archive", True)
        self.provision = self.stub(voice.provision, "main", 0)
        self.ready = self.stub(voice, "ready", None)
        self.connect = self.stub(voice.connect, "main", 0)
        self.preflight = self.stub(voice, "preflight", ("23", ("identity",)))
        self.warm = self.stub(voice, "warm_server", self.sandbox)
        self.stub(voice, "print", None)

    def stub(self, obj, name, result):
        context = patch.object(obj, name, return_value=result, create=True)
        self.addCleanup(context.stop)
        return context.start()

    def test_warm_never_deleted_or_reprovisioned(self):
        self.preflight.return_value = ("43", ("identity",))
        self.assertEqual(voice.run(self.client, self.sandbox, check_only=True), 0)
        self.create.assert_not_called()
        self.provision.assert_not_called()
        self.ready.assert_called_once_with(self.sandbox)
        self.connect.assert_called_once_with([self.sandbox, "--check-only"])
        self.assertNotIn("Start mic", str(voice.print.call_args_list))
        self.client.delete.assert_not_called()

    def test_verified_preview_explains_the_actual_opt_in_without_switching_modes_or_builds(self):
        for build in ("28", "43", "46", "48", "50"):
            with self.subTest(build=build), patch.object(voice, "save_selection") as save:
                voice.print.reset_mock()
                self.connect.reset_mock()
                self.preflight.return_value = (build, ("identity",))
                self.assertEqual(voice.run(self.client, self.sandbox), 0)
                self.connect.assert_called_once_with([self.sandbox], verify_target=unittest.mock.ANY)
                self.assertNotIn("Start mic", str(voice.print.call_args_list))
                self.connect.call_args.kwargs["verify_target"](voice.connect.APP)
                output = "\n".join(call.args[0] for call in voice.print.call_args_list)
                for text in (f"Build {build}", "private voice", "Preview only", "mic starts off",
                             "Session settings", "Launch only", "Keep Remote inference selected",
                             "Apply and restart → Start mic", "without moving windows or typing"):
                    self.assertIn(text, output)
                self.assertEqual("unchecked" in output, int(build) < 48)
                self.assertEqual("Set up Launch only…" in output, int(build) >= 48)
                self.assertNotIn("window control ready", output.lower())
                save.assert_not_called()
                self.create.assert_not_called()

    def test_changed_or_duplicate_copy_at_handoff_gets_no_start_instructions(self):
        self.preflight.return_value = ("43", ("identity",))
        self.assertEqual(voice.run(self.client, self.sandbox), 0)
        verify = self.connect.call_args.kwargs["verify_target"]
        self.preflight.return_value = ("43", ("different",))
        with self.assertRaises(voice.connect.Failure):
            verify(voice.connect.APP)
        self.preflight.side_effect = voice.provision.Failure(voice.DUPLICATE)
        with self.assertRaisesRegex(voice.connect.Failure, "already running"):
            verify(voice.connect.APP)
        self.assertNotIn("Start mic", str(voice.print.call_args_list))
        self.assertNotIn("Opening Realtime Desktop", str(voice.print.call_args_list))
        self.create.assert_not_called()

    def test_own_session_cleans_up_after_quit(self):
        self.assertEqual(voice.run(self.client), 0)
        self.ready.assert_called_once_with(self.sandbox, cold=True)
        self.client.wait_for_creation.assert_called_once_with(self.sandbox, max_attempts=90)
        self.provision.assert_called_once_with([self.sandbox, "--archive", str(voice.BUNDLE),
                                                "--sha256", voice.EXPECTED, "--private-vision"])
        self.connect.assert_called_once_with([self.sandbox], provisioned_profile="prime-vision-small-en-v1",
                                             verify_target=unittest.mock.ANY)
        self.connect.call_args.kwargs["verify_target"](voice.connect.APP)
        self.client.delete.assert_called_once_with(self.sandbox)

    def test_finder_stages_confirm_connection_then_delete_the_owned_host(self):
        phases = []
        self.preflight.return_value = ("53", ("identity",))

        def attach(args, **options):
            self.assertEqual(args, [self.sandbox])
            options["verify_target"](voice.connect.APP)
            options["on_connected"]()
            self.client.delete.assert_not_called()
            return 0

        self.connect.side_effect = attach
        self.assertEqual(voice.run(self.client, progress=phases.append), 0)
        self.assertEqual(phases, ["creating", "assigning", "preparing", "loading", "connecting",
                                  "opening", "connected"])
        self.client.delete.assert_called_once_with(self.sandbox)
        self.assertEqual(len(set(starter.PHASES.values())), len(starter.PHASES))
        self.assertTrue(all(len(starter.PHASES[p]) == 1 for p in phases))
        self.assertIn("menu bar", voice.preview_steps("53"))

    def test_cold_check_only_releases_on_unconfirmed_vision(self):
        self.connect.return_value = 1
        self.assertEqual(voice.run(self.client, check_only=True), 1)
        self.assertIn("--private-vision", self.provision.call_args.args[0])
        self.connect.assert_called_once_with([self.sandbox, "--check-only"],
                                             provisioned_profile="prime-vision-small-en-v1")
        self.client.delete.assert_called_once_with(self.sandbox)

    def test_untrusted_archive_does_not_allocate(self):
        self.archive.return_value = False
        with self.assertRaises(voice.provision.Failure):
            voice.run(self.client)
        self.create.assert_not_called()
        self.client.delete.assert_not_called()

    def test_interrupted_setup_and_failed_provision_release_only_the_new_host(self):
        self.ready.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            voice.run(self.client)
        self.client.delete.assert_called_once_with(self.sandbox)
        self.client.delete.reset_mock()
        self.provision.return_value = 1
        self.assertEqual(voice.run(self.client), 1)
        self.client.delete.assert_called_once_with(self.sandbox)
        self.connect.assert_not_called()

    def test_no_retry_or_deletion_if_borrowed_gateway_drops(self):
        self.connect.return_value = 1
        self.assertEqual(voice.run(self.client, self.sandbox), 1)
        self.create.assert_not_called()
        self.client.delete.assert_not_called()

    def test_readiness_failure_never_replaces_or_removes_a_saved_host(self):
        self.ready.side_effect = voice.provision.Failure("Unavailable")
        with self.assertRaises(voice.provision.Failure):
            voice.run(self.client, self.sandbox)
        self.ready.assert_called_once_with(self.sandbox)
        for call in (self.create, self.provision, self.connect, self.client.delete):
            call.assert_not_called()

    def test_cold_diagnosis_survives_release_without_retry(self):
        self.ready.side_effect = voice.provision.Failure(voice.STARTUP_FAILURES[b"weights"])
        with self.assertRaisesRegex(voice.provision.Failure, "Hugging Face"):
            voice.run(self.client)
        self.create.assert_called_once()
        self.client.delete.assert_called_once_with(self.sandbox)
        self.connect.assert_not_called()

    def test_duplicate_before_billing_or_during_setup(self):
        self.preflight.side_effect = voice.provision.Failure(voice.DUPLICATE)
        with self.assertRaisesRegex(voice.provision.Failure, "Quit the other copy"):
            voice.run(self.client)
        self.create.assert_not_called()
        self.preflight.side_effect = [("23", ()), voice.provision.Failure(voice.DUPLICATE)]
        with self.assertRaisesRegex(voice.provision.Failure, "Quit the other copy"):
            voice.run(self.client)
        self.create.assert_called_once()
        self.client.delete.assert_called_once_with(self.sandbox)
        self.connect.assert_not_called()

    def test_build_changed_while_awaiting_NEW(self):
        with self.assertRaisesRegex(voice.provision.Failure, "No new GPU"):
            voice.run(self.client, identity=("22", ("old",)))
        self.create.assert_not_called()
        self.connect.assert_not_called()

    def test_different_bundle_or_borrowed_hint_during_setup(self):
        self.preflight.side_effect = [("23", (1,)), ("23", (2,))]
        with self.assertRaisesRegex(voice.provision.Failure, "build changed"):
            voice.run(self.client, self.sandbox)
        self.preflight.side_effect = None
        self.warm.return_value = "b" * 24
        with self.assertRaisesRegex(voice.provision.Failure, "server changed"):
            voice.run(self.client, self.sandbox)
        self.create.assert_not_called()
        self.connect.assert_not_called()
        self.client.delete.assert_not_called()

    def test_terminal_closes_during_create(self):
        previous = signal.getsignal(signal.SIGHUP)

        def allocated(_):
            handler = signal.getsignal(signal.SIGHUP)
            self.assertTrue(callable(handler))
            handler(signal.SIGHUP, None)  # Invoke our handler only. No real signal.
            return self.sandbox

        self.create.side_effect = allocated
        with self.assertRaises(KeyboardInterrupt):
            voice.run(self.client)
        self.assertEqual(signal.getsignal(signal.SIGHUP), previous)
        self.client.wait_for_creation.assert_not_called()
        self.client.delete.assert_called_once_with(self.sandbox)

    def test_assignment_and_cleanup_failures_are_private_and_fatal(self):
        self.client.wait_for_creation.side_effect = RuntimeError("secret")
        with self.assertRaisesRegex(voice.provision.Failure, "GPU capacity") as failed:
            voice.run(self.client)
        self.assertNotIn("secret", str(failed.exception))
        self.client.delete.assert_called_once_with(self.sandbox)
        self.client.wait_for_creation.side_effect = None
        self.client.delete.side_effect = RuntimeError("secret")
        with self.assertRaisesRegex(voice.provision.Failure, "confirm shutdown") as unconfirmed:
            voice.run(self.client)
        self.assertNotIn("secret", str(unconfirmed.exception))

    def test_preflight_only_never_calls_the_service(self):
        self.warm.return_value = None
        self.assertEqual(voice.offline(), 0)
        self.archive.assert_called_once()
        self.warm.return_value = self.sandbox
        self.archive.return_value = False
        self.assertEqual(voice.offline(), 0)
        self.warm.side_effect = voice.HintError("expired")
        with self.assertRaisesRegex(voice.provision.Failure, "archive"):
            voice.offline()
        for stage in (self.create, self.provision, self.ready, self.connect):
            stage.assert_not_called()


class Readiness(unittest.TestCase):
    def diagnostic(self, log=None, *, stage=True, waiting=False, role="cold"):
        # All paths are local, disposable stand-ins. No real process test,
        # curl, sleep, command output or credentials.
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / "rt-start.pid").write_text("123\n")
            if stage:
                (root / ".rt-provision").mkdir()
                (root / ".rt-provision/bootstrap").touch()
            if log is not None:
                (root / "rt-start.log").write_text("private-example\n" + log + "\n")
            fake = r"""
            kill() { return 1; }
            sleep() { exit 21; }
            curl() { exit 22; }
            """
            if waiting:
                fake += r"""
                kill() { return 0; }
                grep() {
                    if [[ $1 == -q ]]; then return 1; fi
                    command grep "$@"
                }
                curl() {
                    case "$*" in
                        *9041/v1/health) echo 401 ;;
                        *8089/health) echo 503 ;;
                        *) echo 200 ;;
                    esac
                }
                SECONDS=411
                """
            result = subprocess.run(["/bin/bash", "-c", fake + voice.READY.replace("/root/", work + "/"),
                                     "ready", role], capture_output=True, timeout=3,
                                    env={"PATH": "/usr/bin:/bin"})
        self.assertFalse(result.stderr)
        self.assertEqual(result.returncode, 0 if role == "cold" else 1)
        return result.stdout

    def test_failure_stage_is_the_only_returned_data(self):
        for log, code in [
            ("Failed to prepare models (status 1).", "weights"),
            ("Ready: voice-CUDA after 43.53s.", "weights"),
            ("Failed to prepare voice (status 12).", "voice"),
            ("Ready: models after 14.12s.", "voice"),
            ("Failed to prepare voice-CUDA (status 1).", "cuda"),
            ("SHA-256 mismatch for private-file\nFailed to prepare models (status 1).", "integrity"),
            ("Launching inference. Confirm readiness.\nworker exited with status 2.", "worker"),
            ("Launching inference. Confirm readiness.\nFailed to launch chat.", "chat"),
            ("Launching inference. Confirm readiness.", "gateway"),
            ("RT_READY_TO_AUTH\nRT_VOICE_FAILED=secret", "setup"),
        ]:
            with self.subTest(code=code):
                self.assertEqual(self.diagnostic(log), f"RT_VOICE_FAILED={code}\n".encode())
        self.assertEqual(self.diagnostic(stage=False), b"RT_VOICE_FAILED=packages\n")
        self.assertEqual(self.diagnostic("Launching inference.", waiting=True), b"RT_VOICE_FAILED=vision\n")
        self.assertEqual(self.diagnostic("Failed to prepare voice (status 1).", role="borrowed"), b"")

    def test_only_a_single_known_code_can_supply_cold_help(self):
        for code, help_text in voice.STARTUP_FAILURES.items():
            raw = b"private-example\nRT_VOICE_FAILED=" + code + b"\r\n"
            with patch.object(voice.provision, "prime", return_value=raw) as prime, \
                    patch.object(voice, "print", create=True) as output:
                for cold in (True, False):
                    with self.assertRaises(voice.provision.Failure) as failed:
                        voice.ready("b" * 24, cold=cold)
                    if cold:
                        self.assertEqual(str(failed.exception), help_text)
                    else:
                        self.assertIn("No replacement", str(failed.exception))
                    self.assertNotIn("private-example", str(failed.exception))
                self.assertEqual(prime.call_count, 2)
                self.assertNotIn("private-example", str(output.call_args_list))
        for raw in (b"RT_VOICE_FAILED=private-example\n", b"RT_VOICE_FAILED=chat\nRT_READY_TO_AUTH\n",
                    b"RT_READY_TO_AUTH private-example\n", b"RT_VOICE_FAILED=chat\nRT_VOICE_FAILED=chat\n"):
            with patch.object(voice.provision, "prime", return_value=raw), \
                    self.assertRaisesRegex(voice.provision.Failure, "Prime connection") as failed:
                voice.ready("b" * 24, cold=True)
            self.assertNotIn("private-example", str(failed.exception))

    def test_elapsed_feedback_uses_the_single_remote_wait_and_restores_alarm(self):
        with patch.object(voice.sys, "stdout"), patch.object(voice, "print", create=True) as output, \
                patch.object(signal, "getsignal", return_value=signal.SIG_DFL), \
                patch.object(signal, "getitimer", return_value=(0, 0)), \
                patch.object(signal, "setitimer") as timer, \
                patch.object(signal, "signal", return_value=signal.SIG_DFL) as register, \
                patch.object(voice.time, "monotonic", side_effect=[20, 80]), \
                patch.object(voice.provision, "prime") as prime:
            def waiting(*args, **kwargs):
                register.call_args.args[1](signal.SIGALRM, None)
                raise subprocess.TimeoutExpired("private-example", 1)

            prime.side_effect = waiting
            with self.assertRaisesRegex(voice.provision.Failure, "Prime connection"):
                voice.ready("a" * 24, cold=True)
            prime.assert_called_once()
            self.assertIn("60s elapsed", str(output.call_args_list))
            self.assertNotIn("private-example", str(output.call_args_list))
            timer.assert_called_with(signal.ITIMER_REAL, 0)
            register.assert_called_with(signal.SIGALRM, signal.SIG_DFL)

    def test_existing_alarm_and_saved_server_are_undisturbed(self):
        with patch.object(voice.sys, "stdout"), patch.object(voice, "print", create=True), \
                patch.object(signal, "getitimer", return_value=(3, 0)), \
                patch.object(signal, "setitimer") as timer, patch.object(signal, "signal") as register:
            with voice.startup_feedback(True), voice.startup_feedback(False):
                pass
            timer.assert_not_called()
            register.assert_not_called()


class ExitEvents(unittest.TestCase):
    def test_kernel_watcher_closed_on_exit_timeout_and_disappearance(self):
        # kqueue provides close(), without a context manager on the Mac.
        for result in ([object()], [], ProcessLookupError()):
            queue = Mock(spec=["control", "close"])
            queue.control.side_effect = [result]
            with patch.object(voice, "select") as select:
                select.kqueue.return_value = queue
                select.KQ_EV_ADD = 1
                select.KQ_EV_ONESHOT = 16
                voice.wait_for_quit((123,))
            queue.close.assert_called_once_with()
            self.assertEqual(queue.control.call_count, 1)
            self.assertLessEqual(queue.control.call_args.args[2], 5)


class Recovery(unittest.TestCase):
    def setUp(self):
        self.copies = {
            p: voice.RunningCopy(p, Path(f"/test/{p}/RealtimeDesktop"), str(p), 120000 * p)
            for p in (22, 28)
        }
        self.pids = tuple(self.copies)
        self.identity = ("43", ("original",))
        def stub(name, **kwargs):
            ctx = patch.object(voice, name, **kwargs)
            self.addCleanup(ctx.stop)
            return ctx.start()
        self.running = stub("running_pids", return_value=self.pids)
        self.lookup = stub("running_build", side_effect=self.copies.get)
        self.verify = stub("running_identity", side_effect=lambda copy: (copy.build, ()))
        self.preflight = stub("preflight", return_value=self.identity)
        self.server = stub("warm_server", return_value=None)
        self.archive = stub("verified_archive", return_value=True)
        self.tool = stub("local_tool")
        self.wait = stub("wait_for_quit")
        self.create = stub("create")
        self.stdin = stub("sys", stdin=Mock(), stdout=Mock())
        self.stdin.stdin.isatty.return_value = self.stdin.stdout.isatty.return_value = True

    def launch_ui(self, args, *, timeout):
        self.assertEqual(args[:4], ["/usr/bin/xcrun", "swift", "-swift-version", "5"])
        self.assertEqual(Path(args[4]).name, "RecoverVoice.swift")
        self.assertTrue(Path(args[4]).is_absolute())
        self.request = request = Path(args[-1])
        self.assertEqual(request.stat().st_mode & 0o777, 0o600)
        self.assertEqual(request.parent.stat().st_mode & 0o777, 0o700)
        self.assertEqual(json.loads(request.read_text()), {
            "selected": "43",
            "copies": [dict(pid=c.pid, build=c.build, started_ns=c.started,
                            executable=str(c.app)) for c in self.copies.values()],
        })
        if args[5:-1] == ["--check"]:
            return subprocess.CompletedProcess(args, 0, b"VERIFIED\n")
        self.assertEqual(len(args), 6)
        return subprocess.CompletedProcess(args, 0, b"QUIT\n")

    def test_review_only_checks_by_default_and_removes_the_private_request(self):
        self.tool.side_effect = self.launch_ui
        voice.review_copies("43", self.pids)
        self.assertEqual(self.tool.call_args.args[0][-2], "--check")
        self.assertFalse(self.request.exists())
        self.wait.assert_not_called()
        self.create.assert_not_called()

    def test_interactive_recovery_before_normal_preflight(self):
        self.tool.side_effect = self.launch_ui
        self.assertEqual(voice.interactive_preflight(), (self.identity, None))
        self.assertFalse(self.request.exists())
        self.assertEqual(self.verify.call_count, 2)
        self.wait.assert_called_once_with(self.pids)
        self.assertEqual(self.preflight.call_args_list, [unittest.mock.call(check_only=True),
                                                        unittest.mock.call(diagnose=True)])
        self.assertEqual(self.server.call_count, 3)
        self.create.assert_not_called()

    def test_finder_recovery_uses_nested_consent_helper_even_without_tty(self):
        self.stdin.stdin.isatty.return_value = self.stdin.stdout.isatty.return_value = False
        self.tool.return_value = subprocess.CompletedProcess([], 3, b"")
        with self.assertRaisesRegex(voice.provision.Failure, "cancelled"):
            voice.interactive_preflight(finder=True)
        args = self.tool.call_args.args[0]
        self.assertEqual(len(args), 2)
        self.assertTrue(args[0].endswith("/Helpers/RecoverVoice"))
        self.wait.assert_not_called()
        self.create.assert_not_called()

    def test_expired_hint_requires_explicit_new_before_offering_to_quit(self):
        self.server.side_effect = voice.HintError("expired")
        self.tool.side_effect = self.launch_ui
        with patch("builtins.input", return_value=""), patch.object(voice, "print", create=True):
            with self.assertRaisesRegex(voice.provision.Failure, "No new GPU"):
                voice.interactive_preflight()
        self.tool.assert_not_called()
        with patch("builtins.input", return_value="NEW") as prompt, patch.object(voice, "print", create=True):
            self.assertEqual(voice.interactive_preflight(), (self.identity, None))
        prompt.assert_called_once()
        self.tool.assert_called_once()
        self.create.assert_not_called()

    def test_route_changes_before_quit_cancel_the_dialog_and_warm_choice_is_retained(self):
        server = "a" * 24
        self.server.side_effect = [server, None]
        with self.assertRaisesRegex(voice.provision.Failure, "No new GPU"):
            voice.interactive_preflight()
        self.tool.assert_not_called()
        self.server.side_effect = [server, server, server, None]
        self.tool.side_effect = self.launch_ui
        self.assertEqual(voice.interactive_preflight(), (self.identity, server))
        self.archive.assert_not_called()
        self.create.assert_not_called()

    def test_user_can_cancel_and_unexpected_replies_never_continue(self):
        for code, reply in [(3, b"QUIT\n"), (2, b""), (0, b"VERIFIED\n"), (0, b"QUIT\nsecret")]:
            self.tool.return_value = subprocess.CompletedProcess([], code, reply)
            with self.assertRaises(voice.provision.Failure) as raised:
                voice.interactive_preflight()
            self.assertEqual("cancelled" in str(raised.exception), code == 3)
            self.assertNotIn("secret", str(raised.exception))
        self.tool.side_effect = subprocess.TimeoutExpired("swift", 180)
        with self.assertRaises(voice.provision.Failure):
            voice.interactive_preflight()
        self.wait.assert_not_called()
        self.create.assert_not_called()

    def test_no_dialog_for_invalid_route_duplicate_or_changed_pid_set(self):
        self.archive.return_value = False
        with self.assertRaises(voice.provision.Failure):
            voice.interactive_preflight()
        self.archive.return_value = True
        for unknown in ((22, 22), (22, 77), tuple(range(9)), None, ()):
            with self.assertRaises(voice.provision.Failure):
                voice.review_copies("43", unknown)
        self.running.side_effect = [self.pids, (22,)]
        with self.assertRaises(voice.provision.Failure):
            voice.interactive_preflight()
        self.tool.assert_not_called()
        self.create.assert_not_called()

    def test_noninteractive_and_empty_sessions_never_offer_quit(self):
        for a, b in [(False, True), (True, False), (False, False), (True, True)]:
            self.stdin.stdin.isatty.return_value = a
            self.stdin.stdout.isatty.return_value = b
            if a and b:
                self.running.return_value = ()
            self.assertEqual(voice.interactive_preflight(), (self.identity, None))
        self.preflight.assert_called_with(diagnose=True)
        self.tool.assert_not_called()

    def test_switch_does_not_override_an_app_refusing_to_quit_or_changed_target(self):
        self.tool.side_effect = self.launch_ui
        for later in (voice.provision.Failure(voice.DUPLICATE), ("43", ("changed",))):
            self.preflight.side_effect = [self.identity, later]
            with self.assertRaises(voice.provision.Failure):
                voice.interactive_preflight()
        self.preflight.side_effect = None
        self.server.side_effect = ["b" * 24, "b" * 24, None]
        with self.assertRaises(voice.provision.Failure):
            voice.interactive_preflight()
        self.assertEqual(self.wait.call_count, 3)
        self.create.assert_not_called()


class ProcessMetadata(unittest.TestCase):
    def test_pid_and_same_effective_user_required_before_path_lookup(self):
        pid = 512
        user = os.geteuid()
        with patch.object(voice.sys, "platform", "darwin"), patch.object(ctypes, "CDLL") as library:
            api = library.return_value

            def info(requested, flavor, _, buf, size):
                self.assertEqual((requested, flavor, size), (pid, 3, 136))
                # Independent offsets from the public Darwin proc_bsdinfo layout.
                data = bytearray(size)
                for offset, value in ((12, returned_pid), (20, returned_uid), (120, 42), (128, 12)):
                    data[offset:offset + 4] = value.to_bytes(4, "little")
                buf.raw = bytes(data)
                return size

            def path(requested, buf, _):
                self.assertEqual(requested, pid)
                buf.value = b"/fixture/RealtimeDesktop"
                return len(buf.value)

            api.proc_pidinfo.side_effect = info
            api.proc_pidpath.side_effect = path
            for returned_pid, returned_uid in ((pid + 1, user), (pid, user + 1)):
                self.assertIsNone(voice.process_record(pid))
            api.proc_pidpath.assert_not_called()
            returned_pid, returned_uid = pid, user
            self.assertEqual(voice.process_record(pid), (b"/fixture/RealtimeDesktop", 42_000_012_000))
            api.proc_pidpath.assert_called_once()


class Bundle(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name).resolve()
        contents = root / "Realtime Desktop.app/Contents"
        self.app = contents / "MacOS/RealtimeDesktop"
        self.helper = contents / "Helpers/realtime-desktop"
        self.bridge = contents / "Helpers/LaunchBridge"
        for file in (self.app, self.helper):
            file.parent.mkdir(parents=True)
            file.write_bytes(b"stub")
            file.chmod(0o700)
        self.plist = contents / "Info.plist"
        self.metadata = dict(CFBundleVersion="23", CFBundleExecutable="RealtimeDesktop",
                             CFBundlePackageType="APPL", CFBundleIdentifier="com.cdreetz.RealtimeDesktop",
                             NSMicrophoneUsageDescription="For speech.")
        self.plist.write_bytes(plistlib.dumps(self.metadata))
        self.plist.chmod(0o600)
        self.entitled = True
        self.signed = True
        self.pgrep = 1
        self.pids = b"123\n456\n"
        record = patch.object(voice, "process_record", return_value=None)
        self.record = record.start()
        self.addCleanup(record.stop)
        signed = patch.object(voice.connect.signing, "verify", return_value=True)
        self.verify = signed.start()
        self.addCleanup(signed.stop)
        for change in (patch.object(voice, "DIST", root),
                       patch.object(voice.connect, "APP", self.app),
                       patch.object(voice.connect.select, "kqueue", create=True),
                       patch.object(voice.shutil, "which", return_value="/mock"),
                       patch.object(voice, "local_tool", side_effect=self.tool)):
            change.start()
            self.addCleanup(change.stop)

    def tool(self, args):
        if args[0] == "/usr/bin/pgrep":
            self.assertEqual(args, ["/usr/bin/pgrep", "-x", "-u", str(os.geteuid()), self.app.name])
            return subprocess.CompletedProcess(args, self.pgrep, self.pids)
        self.assertEqual(args[0], "/usr/bin/codesign")
        return subprocess.CompletedProcess(args, 0 if self.signed else 1,
                                           plistlib.dumps({"com.apple.security.device.audio-input": self.entitled}))

    def enable_bridge(self):
        self.metadata.update(CFBundleVersion="32", RTLaunchBridge=True)
        self.plist.write_bytes(plistlib.dumps(self.metadata))
        self.bridge.write_bytes(b"synthetic")
        self.bridge.chmod(0o700)

    def test_diagnostic_preflight_before_gpu_and_unchanged_bundle(self):
        self.enable_bridge()
        calls = []
        def tool(args, **kwargs):
            if args[0] != str(self.bridge):
                return self.tool(args)
            self.assertEqual(args, [str(self.bridge), "--probe", str(self.app.parents[2])])
            self.assertEqual(kwargs, {"timeout": 15})
            calls.append("probe")
            return subprocess.CompletedProcess(args, 0)
        def summary(bundle, build, modern):
            self.assertEqual((bundle, build, modern), (self.app.parents[2], "32", True))
            calls.append("check")
            return ["missing optional permissions"]
        with (patch.object(voice, "local_tool", side_effect=tool),
              patch("setup_access.voice_summary", side_effect=summary) as check,
              patch.object(voice, "print", create=True)):
            self.assertEqual(voice.preflight(diagnose=True)[0], "32")
            self.assertEqual(calls, ["probe", "check"])
            voice.preflight(check_only=True, diagnose=True)
            voice.preflight()
            self.assertEqual(calls, ["probe", "check"])
            check.side_effect = lambda *_: (self.bridge.write_bytes(b"replaced"), [])
            with self.assertRaisesRegex(voice.provision.Failure, "changed"):
                voice.preflight(diagnose=True)

    def test_failed_local_bridge_blocks_before_cold_allocation(self):
        self.enable_bridge()
        def tool(args, **kwargs):
            if args[0] == str(self.bridge):
                raise subprocess.TimeoutExpired("private", 15)
            return self.tool(args)
        with (patch.object(voice, "local_tool", side_effect=tool),
              patch("setup_access.voice_summary") as check,
              patch.object(voice, "create") as create):
            with self.assertRaisesRegex(voice.provision.Failure, "No new GPU") as error:
                voice.offline()
            self.assertNotIn("private", str(error.exception))
            check.assert_not_called()
            create.assert_not_called()

    def test_legacy_only_when_both_marker_and_executable_are_absent(self):
        self.assertIsNone(voice.connect.bridge_for(self.app))
        self.assertEqual(len(voice.preflight()[1]), 3)
        self.verify.assert_not_called()
        self.bridge.write_bytes(b"unmarked")
        self.bridge.chmod(0o700)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        self.bridge.unlink()
        self.bridge.symlink_to(self.helper.with_name("missing"))
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        self.bridge.unlink()
        self.plist.write_bytes(plistlib.dumps({**self.metadata, "RTLaunchBridge": True}))
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()

    def test_signed_panel_requires_versioned_boolean_marker(self):
        self.enable_bridge()
        self.metadata["CFBundleVersion"] = "33"
        for flag in (None, False, "true", 1):
            if flag is not None:
                self.metadata["RTBridgePanelReady"] = flag
            self.plist.write_bytes(plistlib.dumps(self.metadata))
            with self.assertRaises(voice.provision.Failure):
                voice.preflight()
        self.metadata["RTBridgePanelReady"] = True
        self.plist.write_bytes(plistlib.dumps(self.metadata))
        self.assertEqual(voice.preflight()[0], "33")

    def test_signed_bridge_identity_and_build_boundary(self):
        self.enable_bridge()
        before = voice.preflight()
        self.assertEqual((before[0], len(before[1])), ("32", 4))
        self.verify.assert_called_once_with(self.app.parents[2])
        self.assertEqual(voice.connect.bridge_for(self.app), self.bridge)
        self.bridge.unlink()
        for number in ("32", "33", "1024"):
            metadata = {**self.metadata, "CFBundleVersion": number}
            metadata.pop("RTLaunchBridge")
            self.plist.write_bytes(plistlib.dumps(metadata))
            with self.assertRaises(voice.provision.Failure):
                voice.preflight()
        # Marker type is strict even though Python considers True equal to 1.
        self.bridge.write_bytes(b"synthetic")
        self.bridge.chmod(0o700)
        for marker in (False, 0, 1, "true", ["yes"]):
            self.plist.write_bytes(plistlib.dumps({**self.metadata, "RTLaunchBridge": marker}))
            with self.assertRaises(voice.provision.Failure):
                voice.preflight()

    def test_bridge_refuses_malformed_metadata_and_redirects(self):
        self.enable_bridge()
        for raw in (b"bad", b"x" * 65537, plistlib.dumps([self.metadata]),
                    plistlib.dumps({**self.metadata, "CFBundleVersion": 32})):
            self.plist.write_bytes(raw)
            with self.assertRaises(voice.connect.Failure):
                voice.connect.bridge_for(self.app)
        self.plist.write_bytes(plistlib.dumps(self.metadata))
        self.bridge.chmod(0o600)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        self.bridge.unlink()
        self.bridge.symlink_to(self.helper)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        self.verify.assert_not_called()

    def test_bad_bridge_signature_blocks_allocation_and_redacts_errors(self):
        self.enable_bridge()
        client = Mock()
        with patch.object(voice, "create") as create, patch.object(voice.connect, "main") as connect:
            self.verify.return_value = False
            with self.assertRaises(voice.provision.Failure):
                voice.run(client)
            self.verify.side_effect = RuntimeError("private certificate name")
            with self.assertRaises(voice.provision.Failure) as error:
                voice.run(client)
            self.assertNotIn("private", str(error.exception))
            create.assert_not_called()
            connect.assert_not_called()
        client.delete.assert_not_called()

    def test_replacing_only_bridge_during_setup_prevents_launch(self):
        self.enable_bridge()
        before = voice.preflight()
        client = Mock()
        server = "a" * 24

        def replace(_server):
            # Preserve contents, mode and timestamps. Only the inode changes.
            old = self.bridge.stat()
            fresh = self.bridge.with_name("replacement")
            fresh.write_bytes(self.bridge.read_bytes())
            fresh.chmod(0o700)
            os.utime(fresh, ns=(old.st_atime_ns, old.st_mtime_ns))
            fresh.replace(self.bridge)

        with patch.object(voice, "ready", side_effect=replace), patch.object(voice.connect, "main") as connect:
            with self.assertRaisesRegex(voice.provision.Failure, "build changed"):
                voice.run(client, server, identity=before)
            connect.assert_not_called()
        after = voice.preflight()
        self.assertEqual(before[1][:3], after[1][:3])
        self.assertNotEqual(before[1][3], after[1][3])
        client.delete.assert_not_called()

    def test_device_check_and_duplicate_detection(self):
        self.assertEqual(voice.preflight()[0], "23")
        self.pgrep = 0
        with self.assertRaisesRegex(voice.provision.Failure, "already running") as blocked:
            voice.preflight()
        for label in ("Build 23", "no window", "Activity Monitor", "PID 123, 456", "Stop → Quit"):
            self.assertIn(label, str(blocked.exception))
        self.pids = b"123\nsecret\n"
        with self.assertRaises(voice.provision.Failure) as blocked:
            voice.preflight()
        self.assertNotIn("secret", str(blocked.exception))
        self.assertEqual(voice.preflight(check_only=True)[0], "23")
        self.pgrep = 2
        with self.assertRaisesRegex(voice.provision.Failure, "Cannot check"):
            voice.preflight()

    def test_duplicate_blocks_legacy_and_modern_probes_before_launch_or_billing(self):
        self.metadata["CFBundleVersion"] = "28"
        self.plist.write_bytes(plistlib.dumps(self.metadata))
        self.pgrep = 0
        with patch("setup_access.voice_summary") as summary, patch.object(voice, "create") as create:
            for modern in (False, True):
                if modern:
                    self.enable_bridge()
                with self.assertRaisesRegex(voice.provision.Failure, "already running"):
                    voice.offline()
                # The local tool mock also rejects any attempt to start LaunchBridge.
                summary.assert_not_called()
                create.assert_not_called()

    def numbered_copy(self):
        app = voice.DIST / "Mac Build 28" / self.app.relative_to(voice.DIST)
        app.parent.mkdir(parents=True)
        app.write_bytes(b"stub")
        app.chmod(0o700)
        info = app.parents[1] / "Info.plist"
        info.write_bytes(plistlib.dumps({**self.metadata, "CFBundleVersion": "28"}))
        info.chmod(0o600)
        return app, info

    def test_removed_selection_cannot_reuse_a_previously_selected_numbered_copy(self):
        app, _ = self.numbered_copy()
        marker = voice.DIST / ".voice-build"
        marker.write_text("28\n")
        marker.chmod(0o600)
        with patch.object(voice.connect, "APP", app), patch.object(voice, "app_identity", return_value=("28", ())):
            self.assertEqual(voice.preflight()[0], "28")
            marker.unlink()
            with self.assertRaisesRegex(voice.provision.Failure, "Selected Mac build changed"):
                voice.preflight()

    def test_duplicate_names_only_confirmed_local_builds_and_identifies_selected_copy(self):
        app, _ = self.numbered_copy()
        self.pgrep = 0
        self.pids = b"123\n456\n789\n"
        paths = {123: os.fsencode(app), 456: os.fsencode(self.app),
                 789: b"/private/secret/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop"}
        self.record.side_effect = lambda pid: (paths[pid], 2**63)
        with self.assertRaises(voice.provision.Failure) as blocked:
            voice.preflight()
        message = str(blocked.exception)
        for label in ("This shortcut opens Build 23", "Build 28 (PID 123)",
                      "Build 23 (PID 456, selected copy)", "unverified build (PID 789)",
                      "Check setup", "different permissions", "Try Realtime Voice.command",
                      "saving your drafts", "If it can verify these copies", "Quit and Continue"):
            self.assertIn(label, message)
        for value in (str(voice.DIST), "secret", "Mac Build 28/", "Contents/MacOS"):
            self.assertNotIn(value, message)
        self.assertEqual(voice.connect.APP, self.app)

    def test_setup_labels_two_identical_build_numbers_by_exact_path(self):
        app, _ = self.numbered_copy()
        self.plist.write_bytes(plistlib.dumps({**self.metadata, "CFBundleVersion": "28"}))
        self.assertIsNone(voice.running_copies("28"))
        self.pgrep = 0
        paths = {123: os.fsencode(app), 456: os.fsencode(self.app)}
        self.record.side_effect = lambda pid: (paths[pid], 2**63)
        with patch.object(voice.connect, "APP", app):
            labels = voice.running_copies("28")
        self.assertIn("Build 28 (PID 123, selected copy)", labels)
        self.assertIn("Build 28 (PID 456, other copy)", labels)
        self.assertNotIn(str(voice.DIST), labels)

    def installed_copy(self):
        self.enable_bridge()
        bundle = voice.DIST / "home/Applications/Realtime Desktop.app"
        shutil.copytree(self.app.parents[2], bundle)
        for directory in (bundle.parent.parent, bundle.parent, bundle, bundle / "Contents",
                          bundle / "Contents/MacOS", bundle / "Contents/Helpers"):
            directory.chmod(0o700)
        location = patch.object(voice, "installed_bundle", return_value=bundle)
        location.start()
        self.addCleanup(location.stop)
        return bundle / "Contents/MacOS/RealtimeDesktop"

    def modern_copy(self):
        installed = self.installed_copy()
        self.metadata.update(CFBundleVersion="42", RTBridgePanelReady=True)
        (installed.parents[1] / "Info.plist").write_bytes(plistlib.dumps(self.metadata))
        return installed

    def test_installed_choice_round_trip_and_explicit_upgrade(self):
        installed = self.modern_copy()
        marker = voice.DIST / ".voice-build"
        marker.write_text("28\n")
        picked, identity = voice.bind_installed()
        self.assertEqual(picked, installed.parents[2])
        self.assertEqual(voice.select_launcher(), "42")
        self.assertEqual(voice.connect.APP, installed)
        self.assertEqual(voice.preflight(), identity)
        self.assertEqual(marker.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(str(picked), marker.read_text())
        voice.recheck_target(installed, identity)
        # A valid replacement with the same build number needs a new choice.
        installed.write_bytes(b"new!")
        with self.assertRaises(voice.connect.Failure):
            voice.recheck_target(installed, identity)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        voice.bind_installed()
        self.assertEqual(voice.select_launcher(), "42")
        voice.unbind_installed()
        self.assertEqual(marker.read_text(), "28\n")
        self.assertEqual(voice.select_launcher(), "28")
        self.assertEqual(voice.connect.APP.parents[3], voice.DIST / "Mac Build 28")

    def test_pin_requires_all_verified_files_even_when_dist_exists(self):
        installed = self.modern_copy()
        voice.bind_installed()
        voice.select_launcher()
        parent = installed.parents[1]
        for item in [installed, parent / "Helpers/realtime-desktop",
                     parent / "Helpers/LaunchBridge", parent / "Info.plist"]:
            data = item.read_bytes()
            item.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
            with self.assertRaises(voice.provision.Failure):
                voice.select_launcher()
            item.write_bytes(data)
            unsafe = item.with_name("unsafe")
            item.rename(unsafe)
            item.symlink_to(unsafe)
            with self.assertRaises(voice.provision.Failure):
                voice.select_launcher()
            item.unlink()
            unsafe.rename(item)
        self.assertEqual(voice.preflight()[0], "42")
        shutil.rmtree(installed.parents[2])
        with self.assertRaises(voice.provision.Failure):
            voice.select_launcher()
        voice.unbind_installed()
        self.assertFalse((voice.DIST / ".voice-build").exists())
        self.assertIsNone(voice.select_launcher())
        self.assertEqual(voice.connect.APP, self.app)

    def test_failed_selection_preserves_marker_and_serializes_with_voice(self):
        installed = self.modern_copy()
        marker = voice.DIST / ".voice-build"
        marker.write_text("28")
        for change in (patch.object(voice.os, "replace", side_effect=OSError),
                       patch.object(voice, "installed_digest", side_effect=["a"*64, "b"*64]),
                       patch.object(voice, "local_tool", side_effect=OSError)):
            with change, self.assertRaises(voice.provision.Failure):
                voice.bind_installed()
            self.assertEqual(marker.read_text(), "28")
        with voice.voice_lock(), self.assertRaises(voice.provision.Failure):
            voice.bind_installed()
        self.assertEqual(marker.read_text(), "28")
        for path in (installed, installed.parents[2], installed.parents[3]):
            old = path.stat().st_mode
            path.chmod(0o777)
            with self.assertRaises(voice.provision.Failure):
                voice.bind_installed()
            path.chmod(old)
            self.assertEqual(marker.read_text(), "28")

    def test_installed_marker_requires_canonical_trusted_format(self):
        self.installed_copy()  # Legacy Build 32 has no panel readiness check.
        with self.assertRaises(voice.provision.Failure):
            voice.bind_installed()
        marker = voice.DIST / ".voice-build"
        digest = "0" * 64
        for text in [f"installed-v1 32 {digest} -\n", f"installed-v1 42 {digest} 01\n",
                     f"installed-v1 42 {digest} -\n\n", "installed-v1 42 /tmp -\n",
                     f"installed-v1 42 {digest} 28\nmore"]:
            marker.write_text(text)
            with self.assertRaises(voice.provision.Failure):
                voice.select_launcher()
            self.assertEqual(marker.read_text(), text)

    def test_installed_starter_can_review_origin_but_cannot_select_it(self):
        origin = voice.DIST
        self.record.return_value = (os.fsencode(self.app), 2**63)
        with patch.object(voice, "DIST", origin / "other"):
            self.assertIsNone(voice.running_build(123))
            with patch.object(voice, "DEVELOPMENT_DIST", origin):
                copy = voice.running_build(123)
                self.assertEqual(copy.app, self.app)
                self.assertEqual(voice.running_identity(copy), voice.app_identity(self.app))
                self.assertNotEqual(voice.selected_bundle(None), self.app.parents[2])
                self.record.return_value = (os.fsencode(origin) + b"/./Realtime Desktop.app/Contents/MacOS/RealtimeDesktop", 2**63)
                self.assertIsNone(voice.running_build(123))

    def test_running_installed_and_dist_copies_with_same_version_stay_distinct(self):
        installed = self.installed_copy()
        self.pgrep = 0
        paths = {123: os.fsencode(installed), 456: os.fsencode(self.app)}
        self.record.side_effect = lambda pid: (paths[pid], 2**63)
        self.assertEqual(voice.running_build(123), voice.RunningCopy(123, installed, "32", 2**63))
        for selected, chosen, other in [(installed, 123, 456), (self.app, 456, 123)]:
            with patch.object(voice.connect, "APP", selected):
                labels = voice.running_copies("32")
                self.assertIn(f"Build 32 (PID {chosen}, selected copy)", labels)
                self.assertIn(f"Build 32 (PID {other}, other copy)", labels)
                self.assertNotIn(str(voice.DIST), labels)
                with self.assertRaisesRegex(voice.provision.Failure, "already running"):
                    voice.check_duplicate("32")
        self.assertEqual(voice.connect.APP, self.app)

    def test_running_installed_identity_checks_the_actual_tree_and_signature(self):
        installed = self.installed_copy()
        bundle = installed.parents[2]
        self.record.return_value = (os.fsencode(installed), 2**63)
        copy = voice.running_build(123)
        with patch.object(voice, "DIST", voice.DIST / "missing"):
            self.assertEqual(voice.running_identity(copy), voice.app_identity(installed))
            self.verify.assert_called_with(bundle)
            self.verify.return_value = False
            with self.assertRaises(voice.provision.Failure):
                voice.running_identity(copy)
            self.verify.return_value = True
            bridge = bundle / "Contents/Helpers/LaunchBridge"
            for unsafe in (bundle.parent.parent, bundle.parent, bundle, bridge):
                unsafe.chmod(0o777)
                with self.assertRaises(voice.provision.Failure):
                    voice.running_identity(copy)
                unsafe.chmod(0o700)
            bridge.unlink()
            bridge.symlink_to(self.bridge)
            with self.assertRaises(voice.provision.Failure):
                voice.running_identity(copy)
        self.assertEqual(voice.connect.APP, self.app)

    def test_running_installed_requires_exact_path_and_same_process(self):
        installed = self.installed_copy()
        path = os.fsencode(installed)
        bundle = installed.parents[2]
        sibling = bundle.with_name("Other Realtime Desktop.app")
        shutil.copytree(bundle, sibling)
        for invalid in (path.replace(b"/Contents/", b"//Contents/"),
                        path.replace(b"/Contents/", b"/./Contents/"),
                        os.fsencode(sibling / "Contents/MacOS/RealtimeDesktop")):
            self.record.return_value = (invalid, 2**63)
            self.assertIsNone(voice.running_build(123))
        self.record.return_value = (path, 2**63)
        copy = voice.running_build(123)
        self.record.return_value = (os.fsencode(self.app), 2**63)
        with self.assertRaises(voice.provision.Failure):
            voice.running_identity(copy)
        self.record.return_value = (path, 2**63)
        bundle.rename(bundle.with_name("Original.app"))
        bundle.symlink_to(sibling)
        self.assertIsNone(voice.running_build(123))

    def test_comparison_checks_exact_signed_running_copy_without_switching_selection(self):
        self.pgrep = 0
        self.assertEqual(voice.running_pids(), (123, 456))
        app, _ = self.numbered_copy()
        helper = app.parents[1] / "Helpers/realtime-desktop"
        helper.parent.mkdir()
        helper.write_bytes(b"alternative")
        helper.chmod(0o700)
        self.record.return_value = (os.fsencode(app), 2**63)
        copy = voice.running_build(123)
        self.assertEqual(copy, voice.RunningCopy(123, app, "28", 2**63))
        self.assertEqual(voice.running_identity(copy), voice.app_identity(app))
        self.assertEqual(voice.connect.APP, self.app)
        self.assertEqual(voice.app_identity()[0], "23")
        self.signed = False
        with self.assertRaises(voice.provision.Failure):
            voice.running_identity(copy)
        self.signed = True
        helper.chmod(0o777)
        with self.assertRaises(voice.provision.Failure):
            voice.running_identity(copy)
        helper.unlink()
        helper.symlink_to(self.helper)
        with self.assertRaises(voice.provision.Failure):
            voice.running_identity(copy)
        self.assertEqual(voice.connect.APP, self.app)

    def test_comparison_rejects_pid_reuse_before_or_during_signature_check(self):
        first = (os.fsencode(self.app), 2**63)
        self.record.return_value = first
        copy = voice.running_build(456)
        self.assertIsNotNone(copy)
        for changed in (None, (os.fsencode(self.app), 2**63 + 1)):
            self.record.return_value = changed
            with patch.object(voice, "app_identity") as identity:
                with self.assertRaises(voice.provision.Failure):
                    voice.running_identity(copy)
                identity.assert_not_called()
            self.record.return_value = first
            def replaced(app):
                self.assertEqual(app, self.app)
                self.record.return_value = changed
                return "23", ()
            with patch.object(voice, "app_identity", side_effect=replaced):
                with self.assertRaises(voice.provision.Failure):
                    voice.running_identity(copy)

    def test_untrusted_process_output_never_looks_like_no_running_copies(self):
        self.pgrep = 0
        for raw in (b"", b"1\n", b"123\nsecret", b"123\n" * 20, b"9999999999\n"):
            self.pids = raw
            self.assertIn("build unknown", voice.running_copies("28"))
            with self.assertRaisesRegex(voice.provision.Failure, "already running"):
                voice.check_duplicate("28")
        self.record.assert_not_called()

    def test_duplicate_ambiguous_or_replaced_build_has_no_guessed_version(self):
        app, info = self.numbered_copy()
        path = os.fsencode(app)
        self.pgrep, self.pids = 0, b"123\n"

        def unknown():
            with self.assertRaises(voice.provision.Failure) as blocked:
                voice.preflight()
            self.assertIn("unverified build (PID 123)", str(blocked.exception))
            self.assertNotIn("Build 28", str(blocked.exception))
            self.assertNotIn("secret", str(blocked.exception))

        self.record.side_effect = [(path, 2**63), (path, 2**63 + 1)]
        unknown()  # PID reused
        self.record.side_effect = OSError("secret")
        unknown()
        self.record.side_effect = None
        for invalid in ((path, 1), (path + b" --token secret", 2**63),
                        (path.replace(b"/Mac Build", b"/secret/../Mac Build"), 2**63)):
            self.record.return_value = invalid
            unknown()
        self.record.return_value = (path, 2**63)
        for value in ("29", "28\nsecret", "028"):
            info.write_bytes(plistlib.dumps({**self.metadata, "CFBundleVersion": value}))
            unknown()
        info.write_bytes(plistlib.dumps({**self.metadata, "CFBundleVersion": "28"}))
        info.symlink_to(info.rename(info.with_name("secret")))
        unknown()
        info.unlink()
        info.with_name("secret").rename(info)
        app.unlink()
        app.symlink_to(self.app)
        unknown()

    def test_contested_lock_gives_duplicate_help_without_a_second_session(self):
        app, _ = self.numbered_copy()
        self.pgrep, self.pids = 0, b"123\n"
        self.record.return_value = (os.fsencode(app), 2**63)
        with patch.object(voice.sys, "platform", "darwin"), patch.object(voice.sys, "argv", ["voice"]), \
                patch.object(voice.signal, "signal"), patch.object(voice.fcntl, "flock", side_effect=BlockingIOError), \
                patch.object(voice, "choose_server") as choose, patch.object(voice, "print", create=True) as output:
            self.assertEqual(voice.main(), 1)
            self.assertIn("Build 28 (PID 123)", str(output.call_args.args[0]))
            choose.assert_not_called()

    def test_local_build_number_must_match_the_signed_target_and_folder(self):
        path = voice.DIST / ".voice-build"
        path.write_text("23\n")
        path.chmod(0o600)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        folder = voice.DIST / "Mac Build 23"
        folder.mkdir()
        bundle = self.app.parents[2]
        bundle.rename(folder / bundle.name)
        voice.connect.APP = folder / self.app.relative_to(voice.DIST)
        self.assertEqual(voice.preflight()[0], "23")
        for value in ("21", "23/../24", "023", "23\n4", "9" * 20, ""):
            path.write_text(value)
            with self.assertRaises(voice.provision.Failure):
                voice.preflight()
        path.write_text("23")
        path.chmod(0o666)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        path.unlink()
        path.symlink_to(folder / "missing")
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()

    def test_rejects_unusable_bundle(self):
        for field in ("CFBundleIdentifier", "CFBundleVersion", "NSMicrophoneUsageDescription"):
            self.plist.write_bytes(plistlib.dumps({**self.metadata, field: ""}))
            with self.assertRaises(voice.provision.Failure):
                voice.preflight()
        self.plist.write_bytes(plistlib.dumps(self.metadata))
        self.signed = False
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        self.signed, self.entitled = True, False
        with self.assertRaisesRegex(voice.provision.Failure, "microphone"):
            voice.preflight()
        self.entitled = True
        self.helper.chmod(0o600)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()
        self.helper.unlink()
        self.helper.symlink_to(self.app)
        with self.assertRaises(voice.provision.Failure):
            voice.preflight()


class Hints(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.file = Path(work.name) / ".voice-preview"
        self.sandbox = "b" * 24
        for change in (patch.object(voice, "DIST", self.file.parent),
                       patch.object(voice.time, "time", return_value=100),
                       patch.object(voice, "print", create=True)):
            change.start()
            self.addCleanup(change.stop)

    def write(self, text):
        self.file.write_text(text)
        self.file.chmod(0o600)

    def test_only_absent_or_explicit_NEW_uses_cold_path(self):
        self.assertIsNone(voice.choose_server())
        self.write(self.sandbox + " 101\n")
        self.assertEqual(voice.choose_server(), self.sandbox)
        self.write(self.sandbox + " 100\n")
        with patch.object(voice.sys.stdin, "isatty", return_value=False), patch("builtins.input") as prompt:
            with self.assertRaisesRegex(voice.provision.Failure, "No new GPU"):
                voice.choose_server()
            prompt.assert_not_called()
        with patch.object(voice.sys.stdin, "isatty", return_value=True):
            for answer in ("", "yes", "new", "NEW "):
                with patch("builtins.input", return_value=answer), self.assertRaises(voice.provision.Failure):
                    voice.choose_server()
            with patch("builtins.input", return_value="NEW"):
                self.assertIsNone(voice.choose_server())
        self.assertTrue(self.file.exists())

    def test_unsafe_or_corrupt_is_never_absent(self):
        for invalid in ("", "secret 101", self.sandbox + " 101 " * 80):
            self.write(invalid)
            with self.assertRaises(voice.HintError):
                voice.warm_server()
        self.write(self.sandbox + " 101")
        self.file.chmod(0o666)
        with self.assertRaises(voice.HintError):
            voice.warm_server()
        self.file.unlink()
        self.file.symlink_to(self.file.with_name("missing"))
        with self.assertRaises(voice.HintError):
            voice.warm_server()
        self.file.unlink()
        os.mkfifo(self.file)
        with self.assertRaises(voice.HintError):
            voice.warm_server()

    def test_remote_readiness_is_bounded_and_confined(self):
        with patch.object(voice.provision, "prime", return_value=b"RT_READY_TO_AUTH\n") as prime:
            for cold, route in ((False, "borrowed"), (True, "cold")):
                voice.ready(self.sandbox, cold=cold)
                args = prime.call_args.args[0]
                self.assertEqual(args[-1], route)
                self.assertEqual(args[-3], voice.READY)
                self.assertNotIn("token", voice.READY)
                self.assertEqual(prime.call_args.kwargs["timeout"], 445 if cold else 45)
            prime.return_value = b"RT_READY_TO_AUTH\nRT_READY_TO_AUTH\n"
            with self.assertRaises(voice.provision.Failure):
                voice.ready(self.sandbox)

    def test_ready_requires_all_cold_models_but_never_probes_borrowed_backends(self):
        # All commands are shell fixtures. No executable search, network
        # connection, real process signal, delay or access to a PID file.
        fake = r"""
        round=0
        cat() { echo 123; }
        kill() { (( round < 3 )); }
        grep() { return 1; }
        sleep() { round=$((round + 1)); }
        curl() {
            case "$*" in
                *127.0.0.1:9041/v1/health) echo 401; echo gateway >&2 ;;
                *127.0.0.1:8087/health) echo 200; echo chat >&2 ;;
                *127.0.0.1:8088/health)
                    if (( round == 0 )); then echo 503; else echo 200; fi
                    echo worker >&2 ;;
                *127.0.0.1:8089/health)
                    if (( round < 2 )); then echo 503; else echo 200; fi
                    echo vision >&2 ;;
                *) return 1 ;;
            esac
        }
        """
        first = ["gateway", "chat", "worker"]
        for role, probes in (("borrowed", ["gateway"]), ("cold", first + (first + ["vision"]) * 2)):
            result = subprocess.run(["/bin/bash", "-c", fake + voice.READY, "ready", role],
                                    env={"PATH": "/nonexistent"}, capture_output=True, timeout=3, text=True)
            self.assertEqual(result.returncode, 0)
            self.assertEqual(result.stdout, "RT_READY_TO_AUTH\n")
            self.assertEqual(result.stderr.splitlines(), probes)


class FinderRelease(unittest.TestCase):
    def test_installed_start_uses_private_directory_and_rejects_redirect(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(voice, "DIST"), \
                patch.object(voice, "BUNDLE", Path("server.tar.gz")), \
                patch.object(voice, "DEVELOPMENT_DIST"), patch.object(Path, "home", return_value=Path(tmp).resolve()):
            origin = Path.home() / "Documents/old/dist"
            info = {"RTVoiceBuild": "53", "RTDevelopmentDist": str(origin)}
            folder = starter.support_path("53")
            folder.mkdir(parents=True)
            with self.assertRaises(voice.provision.Failure):
                starter.configure(info)
            here = Path.home() / "Applications/Start Realtime Voice.app/Contents/Resources"
            with patch.object(starter, "HERE", here):
                starter.configure(info)
                self.assertEqual(voice.DIST, folder)
                self.assertEqual(voice.BUNDLE, folder / "server.tar.gz")
                self.assertEqual(voice.DEVELOPMENT_DIST, origin)
                folder.rmdir()
                folder.symlink_to(Path.home())
                with self.assertRaises(voice.provision.Failure):
                    starter.configure(info)
                with self.assertRaises(voice.provision.Failure):
                    starter.support_path("../53")

    def test_exact_pinned_app_only(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(voice, "DIST", Path(tmp)):
            marker = Path(tmp, ".voice-build")
            marker.write_text("53\n")
            marker.chmod(0o600)
            archive = Path(tmp, "RealtimeDesktop-53-macOS.zip")
            with zipfile.ZipFile(archive, "w") as data:
                data.writestr("Realtime Desktop.app/Contents/MacOS/RealtimeDesktop", b"fixture")
                data.writestr("__MACOSX/unused", b"meta")
            archive.chmod(0o600)
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            files = {"Contents": None, "Contents/MacOS/RealtimeDesktop": hashlib.sha256(b"fixture").hexdigest()}
            with patch.dict(starter.release.ARCHIVES, {"53": digest}), \
                    patch.object(starter.release, "_verify", return_value=files):
                starter.verify_copy("53")
                files["Contents/extra"] = "untrusted"
                with self.assertRaises(voice.provision.Failure):
                    starter.verify_copy("53")
                del files["Contents/extra"]
                archive.write_bytes(b"wrong")
                with self.assertRaises(voice.provision.Failure):
                    starter.verify_copy("53")


class FinderStarter(unittest.TestCase):
    def setUp(self):
        self.sdk = Mock()
        self.client = self.sdk.SandboxClient.return_value
        self.stages = []
        self.identity = ("53", ("test",))
        from contextlib import ExitStack, nullcontext
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.verify = stack.enter_context(patch.object(starter, "verify_copy"))
        stack.enter_context(patch.dict(sys.modules, {"prime_sandboxes": self.sdk}))
        stack.enter_context(patch.object(voice, "voice_lock", return_value=nullcontext()))
        stack.enter_context(patch.object(voice, "select_launcher", return_value="53"))
        stack.enter_context(patch.object(voice, "preflight", return_value=self.identity))
        stack.enter_context(patch.object(voice.connect, "bridge_for", return_value=Path("/bridge")))
        self.archive = stack.enter_context(patch.object(voice, "verified_archive", return_value=True))
        self.route = stack.enter_context(patch.object(voice, "server_route", return_value=(None, None)))
        self.check = stack.enter_context(patch.object(voice, "interactive_preflight",
                                                      return_value=(self.identity, None)))
        self.launch = stack.enter_context(patch.object(voice, "run", return_value=0))

    def test_offline_no_credentials_or_session(self):
        self.assertEqual(starter.start("53", True, self.stages.append), 0)
        self.verify.assert_called_once_with("53")
        self.sdk.APIClient.assert_not_called()
        self.check.assert_not_called()
        self.launch.assert_not_called()

    def test_unsafe_inputs_do_not_create_sdk_or_quit_any_apps(self):
        self.assertEqual(starter.start("54", False, self.stages.append), starter.WRONG_COPY)
        self.archive.return_value = False
        self.assertEqual(starter.start("53", False, self.stages.append), starter.ARCHIVE)
        self.archive.return_value = True
        self.route.return_value = (None, "invalid")
        self.assertEqual(starter.start("53", False, self.stages.append), starter.ROUTE)
        self.sdk.APIClient.assert_not_called()
        self.check.assert_not_called()
        self.launch.assert_not_called()

    def test_recheck_before_opening_and_release_failure(self):
        self.check.return_value = (("53", ("changed",)), None)
        self.assertEqual(starter.start("53", False, self.stages.append), starter.SETUP)
        self.check.return_value = (self.identity, "another")
        self.assertEqual(starter.start("53", False, self.stages.append), starter.SETUP)
        self.launch.assert_not_called()
        self.check.return_value = (self.identity, None)
        self.assertEqual(starter.start("53", False, self.stages.append), 0)
        self.launch.assert_called_once_with(self.client, None, identity=self.identity, progress=unittest.mock.ANY)

        def fail(*args, **kwargs):
            kwargs["progress"]("release_failed")
            raise voice.provision.Failure("private")

        self.launch.side_effect = fail
        self.assertEqual(starter.start("53", False, self.stages.append), starter.RELEASE)
        self.assertEqual(self.stages, ["release_failed"])


if __name__ == "__main__":
    unittest.main()
