"""Voice Lab menu control protocol. No real browser, desktop helper, or SSH."""
from contextlib import ExitStack, redirect_stdout
from io import BytesIO, StringIO
import os
from pathlib import Path
import runpy
import select
import socket
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch, call
import subprocess


open_lab = runpy.run_path(str(Path(__file__).with_name("connect.py")))["open_lab"]
install_controls = runpy.run_path(str(Path(__file__).with_name("install_client.py")))["install_controls"]
update_connection = install_controls.__globals__["update_connection"]


class ConnectionUpdateTests(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        base = Path(cleanup.enter_context(TemporaryDirectory())).resolve()
        self.support = base / "support"
        self.source = base / "source"
        for folder in [self.support, self.source]:
            for name in ("target/voice-lab-id", "Open Voice Lab.command",
                         "packaging/macos/connect.py", "packaging/macos/signing.py",
                         "lab/connect.py", "target/voice-lab-port"):
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("original")
        (self.support / "target/voice-lab-port").write_text("8123")
        (self.source / "target/voice-lab-port").write_text("8125")
        (self.source / "lab/connect.py").write_text("new_connector = True")
        cleanup.enter_context(patch.dict(update_connection.__globals__, {
            "SUPPORT": self.support, "ROOT": self.source,
        }))
        cleanup.enter_context(redirect_stdout(StringIO()))

    def test_reversible_idempotent_switch_does_not_build_or_replace_apps(self):
        with patch.object(subprocess, "run") as run:
            update_connection()
            update_connection()
            run.assert_not_called()
        backup, = (self.support / "Backups").iterdir()
        self.assertEqual((backup / "connect.py").read_text(), "original")
        self.assertEqual((backup / "voice-lab-port").read_text(), "8123")
        self.assertEqual((self.support / "target/voice-lab-port").read_text(), "8125")
        self.assertEqual((self.support / "lab/connect.py").read_text(), "new_connector = True")

    def test_wrong_sandbox_does_not_switch(self):
        (self.source / "target/voice-lab-id").write_text("different")
        with self.assertRaises(ValueError):
            update_connection()
        self.assertEqual((self.support / "lab/connect.py").read_text(), "original")

    def test_explicit_switch_backs_up_the_id_and_leaves_apps_alone(self):
        name = "target/voice-lab-id"
        (self.support / name).write_text("a"*24)
        (self.source / name).write_text("b"*24 + "\n")
        with self.assertRaises(ValueError):
            update_connection()
        with patch.object(subprocess, "run") as run:
            update_connection(switch_sandbox=True)
            update_connection(switch_sandbox=True)
            run.assert_not_called()
        backup, = (self.support / "Backups").iterdir()
        self.assertEqual((backup / "voice-lab-id").read_text(), "a"*24)
        self.assertEqual((self.support / name).read_text(), "b"*24 + "\n")

    def test_bad_id_cannot_be_published(self):
        name = "target/voice-lab-id"
        (self.support / name).write_text("a"*24)
        (self.source / name).write_text("b"*24 + " -bad")
        with self.assertRaises(ValueError):
            update_connection(switch_sandbox=True)
        self.assertFalse((self.support / "Backups").exists())

    def test_failed_id_change_restores_connector_and_port(self):
        name = "target/voice-lab-id"
        (self.support / name).write_text("a"*24)
        (self.source / name).write_text("b"*24)
        replace = os.replace
        def replace_except_id(src, dest):
            if dest.name == "voice-lab-id":
                raise OSError("test failure")
            replace(src, dest)
        with patch.object(os, "replace", side_effect=replace_except_id), self.assertRaises(OSError):
            update_connection(switch_sandbox=True)
        self.assertEqual((self.support / "lab/connect.py").read_text(), "original")
        self.assertEqual((self.support / "target/voice-lab-port").read_text(), "8123")
        self.assertEqual((self.support / name).read_text(), "a"*24)

    def test_failed_port_change_restores_connector(self):
        replace = os.replace
        def replace_except_port(src, dest):
            if dest.name == "voice-lab-port":
                raise OSError("test failure")
            replace(src, dest)
        with patch.object(os, "replace", side_effect=replace_except_port), self.assertRaises(OSError):
            update_connection()
        self.assertEqual((self.support / "lab/connect.py").read_text(), "original")
        self.assertEqual((self.support / "target/voice-lab-port").read_text(), "8123")


class ControlsInstallTests(unittest.TestCase):
    def setUp(self):
        cleanup = ExitStack()
        self.addCleanup(cleanup.close)
        root = Path(cleanup.enter_context(TemporaryDirectory())).resolve()
        self.app = root / "Voice Lab Controls.app"
        self.app.mkdir()
        self.install = Mock()
        cleanup.enter_context(patch.dict(install_controls.__globals__, {
            "LINK": root / "test.command", "install_helper": self.install
        }))
        self.run = cleanup.enter_context(patch.object(subprocess, "run"))
        cleanup.enter_context(redirect_stdout(StringIO()))

    def test_connection_update_only_verifies_the_existing_controls_app(self):
        install_controls()
        self.run.assert_called_once()
        args = self.run.call_args.args[0]
        self.assertEqual(args[:3], ["/usr/bin/codesign", "--verify", "--strict"])
        self.assertEqual(args[-1], self.app)
        self.assertIn('=identifier "com.cdreetz.VoiceLabControls"', args)
        self.install.assert_not_called()

    def test_explicit_upgrade_builds_and_tests_the_exact_candidate(self):
        install_controls(upgrade=True)
        build = self.run.call_args_list[0].args[0]
        self.assertEqual({Path(s).name for s in build if str(s).endswith(".swift")},
                         {"Controls.swift", "WindowControls.swift", "Drawing.swift"})
        binary = build[-1]
        self.assertEqual(self.run.call_args_list[1], call([binary, "--self-test"], check=True, timeout=15))
        self.install.assert_called_once()
        self.assertEqual(self.install.call_args.args[2], binary)
        self.assertTrue(self.install.call_args.kwargs["upgrade"])

    def test_failed_self_test_does_not_replace_a_working_helper(self):
        self.run.side_effect = [None, subprocess.CalledProcessError(1, "self-test")]
        with self.assertRaises(subprocess.CalledProcessError):
            install_controls(upgrade=True)
        self.install.assert_not_called()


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
