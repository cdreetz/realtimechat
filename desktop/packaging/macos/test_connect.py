"""Offline launcher tests. No Prime, GUI or network access."""
import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

import connect

KEY = "aB" * 32
TOKEN = (KEY + "\n").encode()
READY = b'{"model":"qwen","status":"ready"}'


class TokenFile(unittest.TestCase):
    def test_remote_reader(self):
        # Run only the descriptor validation with synthetic files and a fake HOME.
        with tempfile.TemporaryDirectory() as home:
            path = Path(home) / "rt/gateway.token"
            path.parent.mkdir()

            def check(accepted=False):
                result = subprocess.run([sys.executable, "-I", "-c", connect.READ_TOKEN],
                                        env={"HOME": home}, stdin=subprocess.DEVNULL,
                                        capture_output=True, timeout=5)
                self.assertEqual(result.returncode == 0, accepted)
                self.assertEqual(result.stdout, TOKEN if accepted else b"")
                self.assertNotIn(KEY.encode(), result.stderr)

            path.write_bytes(TOKEN)
            path.chmod(0o600)
            check(True)
            for mode in (0o400, 0o644, 0o700):
                path.chmod(mode)
                check()
            path.chmod(0o600)
            for data in (TOKEN[:-1], TOKEN[1:], b"x" + TOKEN[1:], TOKEN + b"extra"):
                path.write_bytes(data)
                check()
            path.write_bytes(TOKEN)
            path.symlink_to(path.rename(path.with_name("real")))
            check()
            path.unlink()
            os.mkfifo(path, 0o600)
            check()


class Transport(unittest.TestCase):
    def setUp(self):
        self.cleanup = contextlib.ExitStack()
        self.addCleanup(self.cleanup.close)
        self.process = Mock(pid=101)
        self.process.stdout.fileno.return_value = 11
        self.lookup = self.cleanup.enter_context(patch.object(subprocess, "run"))
        self.lookup.return_value = Mock(returncode=0, stdout=b"201\n")
        self.events = self.cleanup.enter_context(patch.object(connect, "select"))
        self.events.KQ_FILTER_PROC = -5
        self.events.KQ_FILTER_READ = -1
        self.events.KQ_NOTE_EXIT = 0x80000000
        self.events.kevent.side_effect = lambda ident, **opts: SimpleNamespace(ident=ident, **opts)

    def test_ssh_exit_detected_while_wrapper_and_pipe_stay_open(self):
        monitor = connect.watch_ssh(self.process, 12, self.cleanup)
        self.assertEqual(self.lookup.call_count, 2)
        for args, _ in self.lookup.call_args_list:
            self.assertEqual(args[0], ["/usr/bin/pgrep", "-P", "101", "-g", "101", "-x", "ssh"])
        queue = self.events.kqueue.return_value
        registered, count, timeout = queue.control.call_args.args
        self.assertEqual((count, timeout), (0, 0))
        self.assertEqual([(e.ident, e.filter) for e in registered], [(201, -5), (11, -1), (12, -1)])
        self.assertEqual(registered[0].fflags, self.events.KQ_NOTE_EXIT)
        queue.control.return_value = [registered[0]]
        with self.assertRaisesRegex(connect.Failure, "tunnel closed"):
            monitor(block=True)
        queue.control.assert_called_with(None, 3, None)

    def test_missing_ambiguous_or_changed_child_fails_closed(self):
        for second in (b"", b"201\n202\n", b"202\n"):
            self.lookup.side_effect = [Mock(returncode=0, stdout=b"201\n"),
                                       Mock(returncode=0, stdout=second)]
            with self.assertRaisesRegex(connect.Failure, "Prime CLI version"):
                connect.watch_ssh(self.process, 12, self.cleanup)

    def test_ssh_cleanup_is_bounded(self):
        self.process.poll.return_value = None
        timeout = subprocess.TimeoutExpired("test", 1)
        self.process.wait.side_effect = [timeout, timeout, -9]
        with patch.object(os, "killpg") as kill:
            connect.close(self.process)
        self.process.stdin.close.assert_called_once()
        self.process.stdout.close.assert_called_once()
        self.assertEqual(self.process.wait.call_args_list,
                         [call(timeout=8), call(timeout=3), call(timeout=2)])
        self.assertEqual(kill.call_args_list, [call(101, signal.SIGTERM), call(101, signal.SIGKILL)])


class BridgeHandshake(unittest.TestCase):
    """Drive the real handshake with a deterministic clock and fake descriptors."""
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.app = Mock()
        self.app.poll.return_value = None
        self.app.stdout.fileno.return_value = 15
        self.ssh, self.events = Mock(), 16
        self.stop = Mock()
        self.check = stack.enter_context(patch.object(connect, "require_tunnel"))
        self.clock = stack.enter_context(patch.object(connect.time, "monotonic", return_value=100))
        self.select = stack.enter_context(patch.object(connect.select, "select"))
        self.select.return_value = ([self.app.stdout], [], [])
        self.read = stack.enter_context(patch.object(os, "read"))

    def confirm(self):
        connect.confirm_launch(self.app, self.ssh, self.events, None, self.stop)

    def test_fragmented_ready_and_unrelated_child_exit(self):
        self.select.side_effect = [([self.app.stdout], [], []), ([self.events], [], []),
                                   ([self.app.stdout], [], [])]
        self.read.side_effect = [b"REA", b"signal", b"DY\n"]
        self.confirm()
        self.assertEqual(self.read.call_args_list, [call(15, 32), call(16, 4096), call(15, 32)])
        self.assertGreaterEqual(self.check.call_count, 3)

    def test_no_eof_prefix_banner_extra_or_dead_process_counts_as_ready(self):
        for chunks in ([b""], [b"READ", b""], [b"READY\r\n"], [b"READY\nREADY\n"],
                       [b"unexpected " + TOKEN], [b"READY\n" + TOKEN]):
            self.read.side_effect = chunks
            with self.assertRaises(connect.Failure) as error:
                self.confirm()
            self.assertNotIn(KEY, str(error.exception))
        self.app.poll.return_value = 4
        self.read.side_effect = [b"READY\n"]
        with self.assertRaisesRegex(connect.Failure, "closed"):
            self.confirm()

    def test_total_deadline_even_if_progress_was_made(self):
        self.clock.side_effect = [100, 113.95, 114]
        self.read.side_effect = [b"READ"]
        with self.assertRaisesRegex(connect.Failure, "timed out"):
            self.confirm()
        self.assertEqual(self.select.call_count, 1)
        self.assertAlmostEqual(self.select.call_args.args[-1], 0.05)

    def test_disconnect_or_stop_wins_over_simultaneous_ready(self):
        self.select.return_value = ([self.app.stdout, self.ssh.stdout], [], [])
        self.read.return_value = b"READY\n"
        self.check.side_effect = [None, connect.Failure(connect.CLOSED)]
        with self.assertRaisesRegex(connect.Failure, "tunnel closed"):
            self.confirm()
        self.read.assert_not_called()
        self.check.side_effect = None
        self.select.return_value = ([self.app.stdout, self.events], [], [])
        self.stop.side_effect = [None, KeyboardInterrupt]
        with self.assertRaises(KeyboardInterrupt):
            self.confirm()
        self.read.assert_called_once_with(self.events, 4096)


class Launcher(unittest.TestCase):
    def run_cli(self, *args, token=TOKEN, status=200, body=READY, action=None,
                platform="darwin", monitor_error=False, provisioned_profile=None, forecasts=None,
                bridge_reply=None, invalid_build=False, verify_target=None, on_connected=None):
        output = io.StringIO()
        reader, writer = os.pipe()
        with contextlib.ExitStack() as stack:
            remote = stack.enter_context(os.fdopen(writer, "wb", buffering=0))
            pipe = stack.enter_context(os.fdopen(reader, "rb", buffering=0))
            remote.write(token)
            self.ssh = Mock(pid=101, stdin=io.BytesIO(), stdout=pipe)
            self.ssh.poll.return_value = None
            self.app = Mock(pid=102, stdin=None, stdout=None, returncode=0)
            self.app.poll.return_value = None if action else 0
            self.bridge = None
            self.order = []
            if bridge_reply is not None:
                self.bridge = connect.APP.parents[1] / "Helpers/LaunchBridge"
                reply, send = os.pipe()
                with os.fdopen(send, "wb") as out:
                    out.write(bridge_reply)
                self.app.stdin = io.BytesIO()
                self.app.stdout = stack.enter_context(os.fdopen(reply, "rb", buffering=0))

                def bridge_wait(timeout):
                    self.order.append((self.app.stdin.closed, self.ssh.stdin.closed, timeout))
                    return self.app.returncode

                self.app.wait.side_effect = bridge_wait
            self.blocks = 0
            self.woke = False
            real_select = connect.select.select

            def simulate(read, write, errors, timeout=None):
                if timeout is None:
                    # Trigger the event in the race window just before select.
                    self.blocks += 1
                    if not action or self.blocks > 1:
                        raise AssertionError("Unexpected second wait or missed child exit")
                    action(remote)
                    ready = real_select(read, write, errors, 1)  # Bound a broken wakeup.
                    self.woke = bool(ready[0])
                    return ready
                return real_select(read, write, errors, timeout)

            stack.enter_context(patch.object(connect.select, "select", side_effect=simulate))
            def mock_watch(process, events, _cleanup):
                def check(block=False):
                    if monitor_error:
                        raise connect.Failure(connect.CLOSED)
                    if block:
                        connect.wait_for_event(process, events)
                return check

            self.watch = stack.enter_context(patch.object(connect, "watch_ssh", side_effect=mock_watch))
            self.package = stack.enter_context(patch.object(connect, "bridge_for", return_value=self.bridge))
            if invalid_build:
                self.package.side_effect = connect.Failure("Invalid signed package")
            self.spawn = stack.enter_context(patch.object(subprocess, "Popen", side_effect=[self.ssh, self.app]))
            self.kill = stack.enter_context(patch.object(os, "killpg"))
            sock = stack.enter_context(patch.object(connect.socket, "socket"))
            sock.return_value.__enter__.return_value.getsockname.return_value = (connect.HOST, 43210)
            http = stack.enter_context(patch.object(connect.http.client, "HTTPConnection"))
            self.client = http.return_value
            self.client.getresponse.return_value.status = status
            self.client.getresponse.return_value.read.return_value = body
            stack.enter_context(patch.object(sys, "platform", platform))
            stack.enter_context(patch.object(Path, "is_file", return_value=True))
            stack.enter_context(patch.object(Path, "is_symlink", return_value=False))
            stack.enter_context(patch.object(os, "access", return_value=True))
            stack.enter_context(patch.dict(os.environ, {"HTTP_PROXY": "bad", "OPENAI_API_KEY": "bad",
                                "RT_REMOTE_API_KEY": "bad", "RT_CHAT_BASE_URL": "bad",
                                "RT_REMOTE_PROFILE": "prime-base-en-v1"}, clear=True))
            if forecasts is not None:
                os.environ["RT_FORECASTS"] = forecasts
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(output))
            code = connect.main(list(args), provisioned_profile=provisioned_profile, verify_target=verify_target,
                                on_connected=on_connected)
        self.assertNotIn(KEY, output.getvalue())
        self.output = output.getvalue()
        self.assertEqual(self.blocks, int(action is not None))
        self.assertEqual(self.woke, action is not None)
        if self.spawn.called:
            self.assertTrue(self.ssh.stdin.closed)
            self.assertNotIn(KEY, str(self.spawn.call_args_list[0]))
        return code

    def test_check_only(self):
        self.assertEqual(self.run_cli("box", "--check-only"), 0)
        self.package.assert_not_called()
        self.assertEqual(self.spawn.call_count, 1)
        (args,), opts = self.spawn.call_args
        self.assertEqual(args[:7], ["prime", "--plain", "sandbox", "ssh", "box", "--", "-T"])
        self.assertEqual(args[args.index("-F") + 1], "none")
        self.assertIn("BatchMode=yes", args)
        self.assertIn("ExitOnForwardFailure=yes", args)
        self.assertEqual(args[args.index("-L") + 1], "127.0.0.1:43210:127.0.0.1:9041")
        self.assertTrue(opts["start_new_session"])
        self.assertEqual(opts["stdin"], subprocess.PIPE)
        self.assertEqual(opts["stdout"], subprocess.PIPE)
        self.client.request.assert_called_once_with("GET", "/v1/health",
                                                   headers={"Authorization": "Bearer " + KEY})
        self.client.close.assert_called_once()
        self.watch.assert_called_once()

    def test_linux_check_only_has_no_kqueue_dependency(self):
        self.assertEqual(self.run_cli("box", "--check-only", platform="linux"), 0)
        self.watch.assert_not_called()

    def test_dropped_transport_before_health_withholds_credentials(self):
        self.assertEqual(self.run_cli("box", monitor_error=True), 1)
        self.client.request.assert_not_called()
        self.assertEqual(self.spawn.call_count, 1)

    def test_preview_only(self):
        self.assertEqual(self.run_cli("box", "--model", "custom",
                                      body=READY.replace(b"qwen", b"custom")), 0)
        (args,), opts = self.spawn.call_args
        self.assertEqual(args, [str(connect.APP)])
        self.assertTrue(opts["start_new_session"])
        self.assertEqual(opts["env"], {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                         "RT_REMOTE_BASE_URL": "http://127.0.0.1:43210/v1",
                         "RT_REMOTE_MODEL": "custom", "RT_REMOTE_API_KEY": KEY})
        for stream in ("stdin", "stdout", "stderr"):
            self.assertEqual(opts[stream], subprocess.DEVNULL)

    def test_signed_bridge_launch_uses_only_selected_bundle_and_verified_environment(self):
        profile = "prime-vision-small-en-v1"
        body = json.dumps(dict(status="ready", model="qwen", profile=profile, server_tasks=True)).encode()

        def finish(_remote):
            self.app.poll.return_value = 0
            signal.raise_signal(signal.SIGCHLD)

        app = Path("/private/Test Bundle/Mac Build 32/Realtime Desktop.app/Contents/MacOS/RealtimeDesktop")
        with patch.object(connect, "APP", app):
            self.assertEqual(self.run_cli("box", "--server-tasks", body=body, forecasts="invalid",
                                          action=finish, bridge_reply=b"READY\n"), 0)
        self.package.assert_called_once_with(app)
        (argv,), options = self.spawn.call_args
        self.assertEqual(argv, [str(app.parents[1] / "Helpers/LaunchBridge"), str(app.parents[2])])
        self.assertEqual(options["env"], {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
                         "RT_REMOTE_BASE_URL": "http://127.0.0.1:43210/v1", "RT_REMOTE_API_KEY": KEY,
                         "RT_REMOTE_MODEL": "qwen", "RT_REMOTE_PROFILE": profile,
                         "RT_REMOTE_TASKS": "server", "RT_FORECASTS": "0"})
        self.assertTrue(options["start_new_session"])
        self.assertEqual(options["stdin"], subprocess.PIPE)
        self.assertEqual(options["stdout"], subprocess.PIPE)
        self.assertEqual(options["stderr"], subprocess.DEVNULL)
        self.assertIn("Opening preview", self.output)
        self.assertEqual(self.order, [(True, False, 8)])
        self.kill.assert_not_called()

    def test_finder_reports_ready_only_after_the_selected_panel_acknowledges(self):
        connected = Mock()
        self.assertEqual(self.run_cli("box", on_connected=connected), 1)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.run_cli("box", bridge_reply=b"READY\nextra", on_connected=connected), 1)
        connected.assert_not_called()

        def finish(_):
            connected.assert_called_once_with()
            self.app.poll.return_value = 0
            signal.raise_signal(signal.SIGCHLD)

        self.assertEqual(self.run_cli("box", bridge_reply=b"READY\n", action=finish,
                                      on_connected=connected), 0)
        connected.assert_called_once_with()

    def test_target_changes_after_handshake_never_start_a_child(self):
        check = Mock(side_effect=connect.Failure("Selected app changed"))
        self.assertEqual(self.run_cli("box", "--check-only", verify_target=check), 0)
        check.assert_not_called()
        self.assertEqual(self.run_cli("box", verify_target=check), 1)
        self.client.getresponse.assert_called_once()
        check.assert_called_once_with(connect.APP)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertIn("Selected app changed", self.output)

    def test_bad_signature_or_launch_failure_never_falls_back_to_direct_exec(self):
        self.assertEqual(self.run_cli("box", invalid_build=True), 1)
        self.assertEqual(self.spawn.call_count, 1)
        for reply in (b"", TOKEN, b"READY\nextra", b"READY\n"):
            # With no action the process has already exited, even if it printed READY.
            self.assertEqual(self.run_cli("box", bridge_reply=reply), 1)
            self.assertEqual(self.spawn.call_count, 2)
            self.assertNotIn("Opening preview", self.output)
            self.assertEqual(self.order, [(True, False, 8)])
            self.kill.assert_not_called()

    def test_bridge_eof_precedes_ssh_cleanup_on_disconnect_and_interrupt(self):
        for action, expected in ((lambda remote: remote.close(), 1),
                                 (lambda _: signal.raise_signal(signal.SIGINT), 130)):
            self.assertEqual(self.run_cli("box", action=action, bridge_reply=b"READY\n"), expected)
            self.assertEqual(self.order, [(True, False, 8)])
            self.assertTrue(self.app.stdout.closed)
            self.kill.assert_not_called()

    def test_forecast_preference_is_local_and_fails_closed(self):
        # Remote metadata must never turn on the separate city lookup.
        body = b'{"status":"ready","model":"qwen","forecasts":true,"server_tasks":true}'
        for value, expected in ((None, None), ("1", "1"), ("0", "0"), ("", "0"),
                                ("true", "0"), ("1 ", "0"), ("1\n", "0"), ("invalid", "0")):
            with self.subTest(value=value):
                self.assertEqual(self.run_cli("box", "--server-tasks", body=body, forecasts=value), 0)
                env = self.spawn.call_args.kwargs["env"]
                self.assertEqual(env.get("RT_FORECASTS"), expected)
                self.assertEqual(env["RT_REMOTE_TASKS"], "server")

    def test_server_tasks_only_by_explicit_request(self):
        body = b'{"status":"ready","model":"qwen","server_tasks":true}'
        self.assertEqual(self.run_cli("box", "--server-tasks"), 1)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.run_cli("box", "--server-tasks", body=body), 0)
        self.assertEqual(self.spawn.call_args.kwargs["env"]["RT_REMOTE_TASKS"], "server")
        self.assertEqual(self.run_cli("box", body=body), 0)
        self.assertNotIn("RT_REMOTE_TASKS", self.spawn.call_args.kwargs["env"])

    def test_optional_profile_only_from_matching_authenticated_response(self):
        def body(profile):
            return json.dumps(dict(status="ready", model="qwen", profile=profile, server_tasks=True)).encode()

        for profile in ("prime-small-en-v1", "prime-base-en-v1",
                        "prime-hosted-small-en-v1", "prime-hosted-base-en-v1",
                        "prime-vision-small-en-v1", "prime-vision-base-en-v1"):
            self.assertEqual(self.run_cli("box", "--server-tasks", body=body(profile)), 0)
            env = self.spawn.call_args.kwargs["env"]
            self.assertEqual(env["RT_REMOTE_PROFILE"], profile)
            self.assertEqual(env["RT_REMOTE_TASKS"], "server")
            self.assertEqual("Qwen3-VL-4B-Instruct Q4_K_M" in self.output, profile.startswith("prime-vision-"))
        for profile in (None, [], {}, 1, True, KEY, "prime-small-en-v1\n", "prime-small-en-v2"):
            self.assertEqual(self.run_cli("box", body=body(profile)), 0)
            self.assertNotIn("RT_REMOTE_PROFILE", self.spawn.call_args.kwargs["env"])
        for status, model in ((403, "qwen"), (200, "other")):
            self.assertEqual(self.run_cli("box", "--model", model, status=status, body=body(connect.PROFILES[0])), 1)
            self.assertEqual(self.spawn.call_count, 1)

    def test_private_vision_requires_exact_alias_and_cold_profile(self):
        expected = "prime-vision-small-en-v1"
        for alias in ("qwen", "Qwen", "other"):
            data = json.dumps(dict(status="ready", model=alias, profile=expected)).encode()
            self.assertEqual(self.run_cli("box", "--model", alias, body=data), 0)
            self.assertEqual(self.spawn.call_args.kwargs["env"].get("RT_REMOTE_PROFILE"),
                             expected if alias == "qwen" else None)
            self.assertEqual("reviewed screenshots" in self.output, alias == "qwen")
            self.assertEqual(self.run_cli("box", "--check-only", "--model", alias, body=data,
                                          provisioned_profile=expected), int(alias != "qwen"))
            self.assertEqual(self.spawn.call_count, 1)
        for profile in (None, "prime-small-en-v1", "prime-hosted-small-en-v1", "prime-vision-base-en-v1"):
            data = json.dumps(dict(status="ready", model="qwen", profile=profile)).encode()
            self.assertEqual(self.run_cli("box", body=data, provisioned_profile=expected), 1)
            self.assertEqual(self.spawn.call_count, 1)

    def test_pinned_provision_requires_verified_health_profile(self):
        args = dict(provisioned_profile="prime-small-en-v1")
        body = b'{"model":"qwen","status":"ready","profile":"prime-small-en-v1"}'
        self.assertEqual(self.run_cli("box", body=body, **args), 0)
        self.assertEqual(self.spawn.call_args.kwargs["env"]["RT_REMOTE_PROFILE"], "prime-small-en-v1")
        body = b'{"model":"qwen","status":"ready","profile":"prime-hosted-base-en-v1"}'
        self.assertEqual(self.run_cli("box", body=body, **args), 1)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.run_cli("box", **args), 1)
        self.assertEqual(self.run_cli("box", "--check-only", **args), 1)
        self.assertEqual(self.run_cli("box", provisioned_profile="unrecognized"), 1)
        self.assertEqual(self.run_cli("box", status=401, **args), 1)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.run_cli("box", "--provisioned-profile", "prime-small-en-v1"), 1)
        self.spawn.assert_not_called()

    def test_invalid_inputs_never_spawn(self):
        for args in (("box;echo",), ("-L",), ("box", "--live"), ("box", "--check"),
                     ("box", "--model", "bad\nmodel")):
            self.assertEqual(self.run_cli(*args), 1)
            self.spawn.assert_not_called()

    def test_malformed_ssh_output_never_sends_credentials(self):
        for data in (b"banner\n" + TOKEN, TOKEN + b"x", b"z" * 64 + b"\n"):
            self.assertEqual(self.run_cli("box", token=data), 1)
            self.client.request.assert_not_called()
            self.assertEqual(self.spawn.call_count, 1)

    def test_unhealthy_never_launches_or_redirects(self):
        for status, body in ((302, READY), (401, READY), (200, READY.replace(b"ready", b"loading")),
                             (200, READY.replace(b"qwen", b"other")), (200, TOKEN),
                             (200, READY + b" " * 4096)):
            self.assertEqual(self.run_cli("box", status=status, body=body), 1)
            self.client.request.assert_called_once()
            self.assertEqual(self.spawn.call_count, 1)

    def test_app_exit_wakes_launcher_and_restores_sigchld(self):
        previous = signal.getsignal(signal.SIGCHLD)

        def quit_app(_remote):
            self.app.poll.return_value = 0
            signal.raise_signal(signal.SIGCHLD)

        self.assertEqual(self.run_cli("box", action=quit_app), 0)
        self.assertEqual(signal.getsignal(signal.SIGCHLD), previous)
        self.kill.assert_not_called()

    def test_tunnel_eof_stops_app_before_cli_exits(self):
        self.assertEqual(self.run_cli("box", action=lambda remote: remote.close()), 1)
        self.kill.assert_called_once_with(self.app.pid, signal.SIGTERM)

    def test_tunnel_exit_stops_app_even_with_open_pipe(self):
        def disconnect(_remote):
            self.ssh.poll.return_value = 1
            signal.raise_signal(signal.SIGCHLD)

        self.assertEqual(self.run_cli("box", action=disconnect), 1)
        self.kill.assert_called_once_with(self.app.pid, signal.SIGTERM)

    def test_interrupt_stops_app_and_restores_signal_handler(self):
        previous = signal.getsignal(signal.SIGINT)

        def interrupt(_remote):
            signal.raise_signal(signal.SIGINT)

        self.assertEqual(self.run_cli("box", action=interrupt), 130)
        self.assertEqual(signal.getsignal(signal.SIGINT), previous)
        self.kill.assert_called_once_with(self.app.pid, signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
