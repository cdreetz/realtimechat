"""Offline checks with synthetic streams. Never start a process or a tunnel."""
import asyncio
from contextlib import nullcontext
import json
from pathlib import Path
import plistlib
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, MagicMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_voice_preview as v

ARGS = ["App.zip", "--sha256", "a" * 64, "--preview", "b" * 24, "--clip", "place.pcm"]
RESULT = dict(transcript_ms=760.5, open_ms=1700, place_ms=3000, final_ms=4600,
              answer_ms=4900, pcm_ms=5110, followup_ms=25, stop_ms=5.5,
              recognized=True, on_topic=True, interrupted=True, clean=True)
METRICS = dict(asr_connections=1, asr_bytes=96000, asr_partials=14, asr_commits=1,
               asr_finals=1, withheld=0, rejected=0, chat_requests=1, tts_connections=1,
               tts_speaks=1, tts_bytes=9830, tts_done=0)


def success(**changes):
    return b"VOICE_PREVIEW " + json.dumps(dict(RESULT, **changes)).encode() + b"\n"


def reader(raw):
    stream = asyncio.StreamReader()
    stream.feed_data(raw)
    stream.feed_eof()
    return stream


class Checks(unittest.TestCase):
    def test_no_other_mode_or_ambient_route(self):
        self.assertEqual(v.arguments(ARGS).preview, "b" * 24)
        self.assertFalse(v.arguments(ARGS).via_bridge)
        self.assertTrue(v.arguments(ARGS + ["--via-bridge"]).via_bridge)
        for extra in ("--live", "--probe", "--move-calculator", "--launch-only", "--pre", "--url",
                      "--via", "--via-bridge=0"):
            with self.assertRaises(v.Check):
                v.arguments(ARGS + [extra])
        for key in ("--preview", "--sha256"):
            args = ARGS.copy()
            args[args.index(key) + 1] = "https://example.invalid"
            with self.assertRaises(v.Check):
                v.arguments(args)

    def test_output_contract(self):
        self.assertEqual(v.result(success(), 0), RESULT)
        for bad in (success(clean=1), success(interrupted=False), success(live=False),
                    success(followup_ms=-1), success(stop_ms=True), success(answer_ms=float("nan")),
                    success(place_ms=4600), success(open_ms=3001), success(pcm_ms=4500),
                    success().replace(b"{", b'{"clean": true,'), success() + b"extra\n"):
            with self.assertRaises(v.Check):
                v.result(bad, 0)
        with self.assertRaisesRegex(v.Check, "unknown"):
            v.result(b"VOICE_PREVIEW_ERROR sensitive\n", 1)
        with self.assertRaisesRegex(v.Check, "navigation"):
            v.result(b"VOICE_PREVIEW_ERROR navigation\n", 1)

    def test_private_profile_required_before_preview_and_cleanup_on_leak(self):
        args = v.arguments(ARGS)
        ssh = Mock()
        with (patch.object(v, "recording", return_value=b"fixture"),
              patch.object(v, "prepare", return_value=("test-app", "test-helper")),
              patch.object(v, "connect", ssh), patch.object(v, "preview", AsyncMock()) as launch,
              patch.object(v.acceptance, "run", return_value=(0, b"101\n")),
              patch.object(v.acceptance, "stop_extracted") as cleanup):
            ssh.tunnel.return_value = (Mock(), 9999)
            for profile in (None, "prime-hosted-small-en-v1", "prime-vision-base-en-v1"):
                ssh.health.return_value = profile
                with self.assertRaises(v.Check):
                    v.run(args, {})
            launch.assert_not_awaited()
            ssh.health.return_value = v.PROFILE
            with self.assertRaisesRegex(v.Check, "running"):
                v.run(args, {})
            launch.assert_awaited_once()
            self.assertEqual(ssh.health.call_args.args[4:], ("qwen",))
            cleanup.assert_called_once()
            self.assertEqual(ssh.close.call_count, 4)

    def test_only_one_conversation_with_interruptible_audio(self):
        relay = Mock(failed=Mock(is_set=Mock(return_value=False)))
        for done in (0, 1):
            relay.metrics = dict(METRICS, tts_done=done)
            v.check_relay(relay)
        for key, value in (("chat_requests", 2), ("asr_finals", 0), ("asr_partials", 0),
                           ("withheld", 1), ("rejected", 1), ("tts_bytes", 0), ("tts_speaks", 2)):
            relay.metrics = dict(METRICS, **{key: value})
            with self.assertRaises(v.Check):
                v.check_relay(relay)


class BridgePackage(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name).resolve()
        self.app = self.root / v.acceptance.NAME
        self.launcher = self.app / "Contents/MacOS/RealtimeDesktop"
        self.helper = self.app / "Contents/Helpers/realtime-desktop"
        self.bridge = self.app / "Contents/Helpers/LaunchBridge"
        for path in (self.launcher, self.helper, self.bridge):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
            path.chmod(0o700)
        self.info = self.app / "Contents/Info.plist"
        self.meta = dict(CFBundleExecutable=self.launcher.name, CFBundlePackageType="APPL",
                         CFBundleVersion="33", CFBundleIdentifier=v.acceptance.signing.APP_ID,
                         RTLaunchBridge=True, RTBridgePanelReady=True)
        self.info.write_bytes(plistlib.dumps(self.meta))
        self.args = v.arguments(ARGS + ["--via-bridge"])
        self.enterContext(patch.object(v.mac_placement, "prepare", return_value=self.helper))
        self.verify = self.enterContext(patch.object(v.acceptance.signing, "verify", return_value=True))

    def prepare(self, build="33"):
        return v.prepare(self.args, self.root, {}, dict(build=build))

    def test_exact_package_flags_and_signature_no_downgrade(self):
        self.assertEqual(self.prepare(), (self.launcher, self.helper))
        self.verify.assert_called_once_with(self.app)
        self.verify.return_value = False
        with self.assertRaises(v.Check):
            self.prepare()
        self.verify.return_value = True
        for key in ("RTBridgePanelReady", "RTLaunchBridge"):
            for invalid in (None, 1, False, "true"):
                metadata = self.meta.copy()
                if invalid is None:
                    del metadata[key]
                else:
                    metadata[key] = invalid
                self.info.write_bytes(plistlib.dumps(metadata))
                with self.assertRaises(v.Check):
                    self.prepare()
        self.info.write_bytes(plistlib.dumps(dict(self.meta, CFBundleVersion="32")))
        with self.assertRaises(v.Check):
            self.prepare("32")
        self.info.write_bytes(plistlib.dumps(dict(self.meta, CFBundleVersion="32", RTBridgePanelReady=False)))
        self.assertEqual(v.prepare(v.arguments(ARGS), self.root, {}, dict(build="32")),
                         (self.launcher, self.helper))

    def test_reject_relocated_binaries_or_bundles(self):
        for path in (self.bridge, self.helper, self.launcher, self.info, self.app):
            other = path.rename(self.root / "other")
            path.symlink_to(other)
            with self.assertRaises(v.Check):
                self.prepare()
            path.unlink()
            other.rename(path)
        self.bridge.chmod(0o600)
        with self.assertRaises(v.Check):
            self.prepare()
        self.bridge.unlink()
        with self.assertRaises(v.Check):
            self.prepare()

    def test_bridge_scoped_shutdown_and_cleanup(self):
        ssh = Mock()
        ssh.tunnel.return_value = (Mock(), 9999)
        ssh.health.return_value = v.PROFILE
        row = dict(build="33")
        with (patch.object(v, "recording", return_value=b"fixture"),
              patch.object(v, "TemporaryDirectory", return_value=nullcontext(self.root)),
              patch.object(v, "connect", ssh), patch.object(v, "preview", AsyncMock()) as launch,
              patch.object(v.acceptance, "run", return_value=(0, b"101\n")) as owners,
              patch.object(v.acceptance, "stop_extracted") as cleanup):
            with self.assertRaisesRegex(v.Check, "running"):
                v.run(self.args, row)
            self.assertIs(row["via_bridge"], True)
            self.assertIs(launch.await_args.kwargs["via_bridge"], True)
            owners.assert_called_once_with(
                ["/usr/sbin/lsof", "-nP", "-t", "--", self.launcher, self.helper, self.bridge],
                self.root, timeout=4, capture="owners")
            cleanup.assert_called_once_with(self.app, self.root)


class Launcher(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.relay = MagicMock(metrics=METRICS, reason=None, failed=asyncio.Event(), evidence=[], progress=[],
                               env=dict(RT_REMOTE_BASE_URL="http://127.0.0.1:1234/v1",
                                        RT_REMOTE_MODEL="qwen", RT_REMOTE_API_KEY="c" * 64))
        self.proc = Mock(pid=999, stdout=reader(success()), stderr=reader(b"untrusted\n"),
                         wait=AsyncMock(return_value=0), returncode=0)

    async def test_fixed_input_isolated_environment_and_only_preview(self):
        row = {}
        token, verify = "server-secret", Mock()
        with TemporaryDirectory() as work:
            root = Path(work)
            env = dict(HOME=work, PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "tasks"), RT_FORECASTS="0")

            async def launch(*argv, **kw):
                self.assertEqual(argv, ("test-app", "--voice-preview"))
                self.assertTrue(kw["start_new_session"])
                self.assertEqual(kw["stdin"].read(), b"fixture")
                self.assertEqual(kw["env"], dict(env, **self.relay.env, RT_REMOTE_PROFILE=v.PROFILE))
                self.assertNotIn(token, repr(kw))
                return self.proc

            with (patch.object(v, "Relay", return_value=self.relay) as relay,
                  patch.object(asyncio, "create_subprocess_exec", launch)):
                await v.preview("test-app", root, env, b"fixture", (9999, token, verify), row)
                relay.assert_called_once_with(9999, token, verify_tunnel=verify, preview=True)
        self.assertEqual(row, dict(RESULT, relay=METRICS, evidence=[], progress=[]))
        self.assertGreaterEqual(verify.call_count, 2)

    async def test_refusal_terminates_only_new_process_group(self):
        self.relay.failed.set()
        self.proc.stdout = asyncio.StreamReader()
        self.proc.returncode = None
        with (TemporaryDirectory() as work, patch.object(v, "Relay", return_value=self.relay),
              patch.object(asyncio, "create_subprocess_exec", AsyncMock(return_value=self.proc)),
              patch.object(v.os, "killpg") as kill):
            with self.assertRaisesRegex(v.Check, "rejected"):
                await v.preview("test-app", Path(work), {}, b"fixture", (9999, "test", Mock()), {})
            kill.assert_called_once_with(self.proc.pid, v.signal.SIGKILL)
            self.proc.wait.assert_awaited_once()

    async def test_bridge_uses_same_fixture_and_isolated_environment_and_one_receipt(self):
        row = {}
        with (TemporaryDirectory() as work, patch.object(v, "Relay", return_value=self.relay)):
            root = Path(work).resolve()
            app = root / v.acceptance.NAME
            launcher = app / "Contents/MacOS/RealtimeDesktop"
            env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "tasks"), RT_FORECASTS="0")

            async def launch(*argv, **kw):
                self.assertEqual(argv, (app / "Contents/Helpers/LaunchBridge", "--voice-preview", str(app)))
                self.assertEqual(kw["stdin"].read(), b"fixture")
                self.assertEqual(kw["env"], dict(env, **self.relay.env, RT_REMOTE_PROFILE=v.PROFILE))
                self.assertNotIn("server-secret", repr(kw))
                return self.proc

            route = (9999, "server-secret", Mock())
            with patch.object(asyncio, "create_subprocess_exec", AsyncMock(side_effect=launch)) as start:
                await v.preview(launcher, root, env, b"fixture", route, row, via_bridge=True)
                self.assertEqual(row, dict(RESULT, relay=METRICS, evidence=[], progress=[]))
                self.proc.stdout = reader(b"READY\n" + success())
                with self.assertRaisesRegex(v.Check, "extra"):
                    await v.preview(launcher, root, env, b"fixture", route, {}, via_bridge=True)
                self.assertEqual(start.await_count, 2)

    async def test_only_fixed_diagnostic_markers(self):
        self.proc.stderr = reader(b"VOICE_PREVIEW_FAILURE sensitive\nVOICE_PREVIEW_FAILURE panel\n")
        row = {}
        with self.assertRaisesRegex(v.Check, "Conflicting"):
            await v.exchange(self.proc, row)
        self.assertEqual(row, {"failure_stage": "panel"})
        self.proc.stdout = reader(success() + b"extra\n")
        with self.assertRaisesRegex(v.Check, "extra"):
            await v.exchange(self.proc, {})


if __name__ == "__main__":
    unittest.main()
