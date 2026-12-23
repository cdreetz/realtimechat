"""Voice Lab menu control protocol. No real browser, desktop helper, or SSH."""
from contextlib import ExitStack, redirect_stdout
from io import BytesIO, StringIO
import os
from pathlib import Path
import runpy
import select
import socket
import unittest
from unittest.mock import Mock, patch


open_lab = runpy.run_path(str(Path(__file__).with_name("connect.py")))["open_lab"]


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.cleanup = ExitStack()
        self.addCleanup(self.cleanup.close)
        read, write = os.pipe()
        self.reader = self.cleanup.enter_context(os.fdopen(read, "rb", buffering=0))
        self.writer = self.cleanup.enter_context(os.fdopen(write, "wb", buffering=0))
        self.process = Mock(stdout=BytesIO(b"a" * 64 + b"\n"))
        self.transport = Mock()
        self.transport.watch_ssh.side_effect = self.watch
        self.browser = Mock()
        self.pointer = Mock(return_value=b".49222." + b"b" * 64)
        self.http = Mock()
        self.http.HTTPConnection.return_value.getresponse.return_value.status = 200
        self.cleanup.enter_context(patch.dict(open_lab.__globals__, {
            "transport": self.transport, "browser": self.browser, "pointer": self.pointer,
            "http": Mock(client=self.http),
        }))
        self.stdout = self.cleanup.enter_context(redirect_stdout(StringIO()))

    def watch(self, process, reader, cleanup):
        def monitor(block=False):
            self.assertTrue(block)
            self.assertTrue(select.select([reader], [], [], 1)[0], "Menu command didn't wake monitor")
            os.read(reader, 4096)
        return monitor

    def test_tunnel_reuses_closed_origin_but_avoids_live_listener(self):
        local_port = open_lab.__globals__["local_port"]
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            port = listener.getsockname()[1]
            self.assertNotEqual(local_port(port), port)
            with socket.create_connection(listener.getsockname(), timeout=1) as client:
                conn, _ = listener.accept()
                conn.close()
                self.assertEqual(client.recv(1), b"")
        self.assertEqual(local_port(port), port)

    def test_reopen_then_quit(self):
        def browser(url):
            if self.browser.call_count == 1:
                self.writer.write(b"R")
            else:
                self.writer.close()

        self.browser.side_effect = browser
        open_lab(self.process, 48123, self.cleanup, self.reader)
        self.assertEqual(self.browser.call_count, 2)
        self.assertEqual(self.browser.call_args_list[0], self.browser.call_args_list[1])
        self.assertEqual(self.browser.call_args.args[0],
                         b"http://127.0.0.1:48123/#" + b"a" * 64 + b".49222." + b"b" * 64)
        self.transport.watch_ssh.assert_called_once()
        self.pointer.assert_called_once()
        self.assertEqual(self.stdout.getvalue(), "READY 48123\n" * 2)

    def test_marker_confirmation_is_correlated_and_never_reopens_a_tab(self):
        def browser(url):
            panel = self.pointer.call_args.args[-1]
            stamp = b"1234567890123456"
            def respond(*args, **kwargs):
                self.assertEqual(args, ("MARK", stamp.decode(), "screen 1280x720 point 100 200"))
                self.writer.write(b"M0000000000000000S")
                self.writer.write(b"M" + stamp[:7])
                self.writer.write(stamp[7:] + b"N")
            with patch("builtins.print", side_effect=respond):
                self.assertEqual(panel(stamp, b"screen 1280x720 point 100 200"), b"multiple_displays")
            self.assertEqual(panel.pending, {})
            self.writer.close()

        self.browser.side_effect = browser
        with patch.dict(os.environ, RT_LAB_INDICATOR="2"):
            open_lab(self.process, 48123, self.cleanup, self.reader)
        self.browser.assert_called_once()

    def test_rechecks_tunnel_before_reopening(self):
        self.browser.side_effect = lambda _: self.writer.write(b"R")
        self.transport.require_tunnel.side_effect = [None, None, None, EOFError("Tunnel closed")]
        with self.assertRaises(EOFError):
            open_lab(self.process, 48123, self.cleanup, self.reader)
        self.browser.assert_called_once()
        self.assertEqual(self.stdout.getvalue(), "READY 48123\n")

    def test_unrecognized_command_ends_session(self):
        self.browser.side_effect = lambda _: self.writer.write(b"?")
        open_lab(self.process, 48123, self.cleanup, self.reader)
        self.browser.assert_called_once()


if __name__ == "__main__":
    unittest.main()
