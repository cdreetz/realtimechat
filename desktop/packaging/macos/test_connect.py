"""Offline launcher tests. No Prime, GUI or network access."""
import contextlib
import io
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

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


class Launcher(unittest.TestCase):
    def run_cli(self, *args, token=TOKEN, status=200, body=READY, action=None):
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
            self.spawn = stack.enter_context(patch.object(subprocess, "Popen", side_effect=[self.ssh, self.app]))
            self.kill = stack.enter_context(patch.object(os, "killpg"))
            sock = stack.enter_context(patch.object(connect.socket, "socket"))
            sock.return_value.__enter__.return_value.getsockname.return_value = (connect.HOST, 43210)
            http = stack.enter_context(patch.object(connect.http.client, "HTTPConnection"))
            self.client = http.return_value
            self.client.getresponse.return_value.status = status
            self.client.getresponse.return_value.read.return_value = body
            stack.enter_context(patch.object(sys, "platform", "darwin"))
            stack.enter_context(patch.object(Path, "is_file", return_value=True))
            stack.enter_context(patch.object(Path, "is_symlink", return_value=False))
            stack.enter_context(patch.object(os, "access", return_value=True))
            stack.enter_context(patch.dict(os.environ, {"HTTP_PROXY": "bad", "OPENAI_API_KEY": "bad",
                                "RT_REMOTE_API_KEY": "bad", "RT_CHAT_BASE_URL": "bad"}, clear=True))
            stack.enter_context(contextlib.redirect_stdout(output))
            stack.enter_context(contextlib.redirect_stderr(output))
            code = connect.main(list(args))
        self.assertNotIn(KEY, output.getvalue())
        self.assertEqual(self.blocks, int(action is not None))
        self.assertEqual(self.woke, action is not None)
        if self.spawn.called:
            self.assertTrue(self.ssh.stdin.closed)
            self.assertNotIn(KEY, str(self.spawn.call_args_list[0]))
        return code

    def test_check_only(self):
        self.assertEqual(self.run_cli("box", "--check-only"), 0)
        self.assertEqual(self.spawn.call_count, 1)
        (args,), opts = self.spawn.call_args
        self.assertEqual(args[:7], ["prime", "--plain", "sandbox", "ssh", "box", "--", "-T"])
        self.assertIn("ExitOnForwardFailure=yes", args)
        self.assertEqual(args[args.index("-L") + 1], "127.0.0.1:43210:127.0.0.1:9041")
        self.assertTrue(opts["start_new_session"])
        self.assertEqual(opts["stdin"], subprocess.PIPE)
        self.assertEqual(opts["stdout"], subprocess.PIPE)
        self.client.request.assert_called_once_with("GET", "/v1/health",
                                                   headers={"Authorization": "Bearer " + KEY})
        self.client.close.assert_called_once()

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

    def test_server_tasks_only_by_explicit_request(self):
        body = b'{"status":"ready","model":"qwen","server_tasks":true}'
        self.assertEqual(self.run_cli("box", "--server-tasks"), 1)
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.run_cli("box", "--server-tasks", body=body), 0)
        self.assertEqual(self.spawn.call_args.kwargs["env"]["RT_REMOTE_TASKS"], "server")
        self.assertEqual(self.run_cli("box", body=body), 0)
        self.assertNotIn("RT_REMOTE_TASKS", self.spawn.call_args.kwargs["env"])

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
