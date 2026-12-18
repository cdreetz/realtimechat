"""Offline tests of Mac acceptance logic. No real binaries or desktop access."""
import contextlib
import io
import json
from pathlib import Path
import plistlib
import tempfile
import unittest
from unittest.mock import call, MagicMock, patch
import zipfile

import acceptance as app
import publish


BUILD = b"""Load command 10
      cmd LC_BUILD_VERSION
  cmdsize 32
 platform MACOS
    minos 13.0
      sdk 26.2
   ntools 1
     tool LD
  version 1230.0
"""


class Acceptance(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        # signing.verify has its own subprocess boundary outside app.run.
        signing = patch.object(app.signing, "_codesign", return_value=b"")
        self.sign_tool = signing.start()
        self.addCleanup(signing.stop)
        self.zip = Path(work.name) / "private-user-supplied-path.zip"
        self.cmds = []
        self.info = {
            "CFBundleIdentifier": "com.cdreetz.RealtimeDesktop",
            "CFBundleExecutable": "RealtimeDesktop", "CFBundlePackageType": "APPL",
            "CFBundleVersion": "12", "CFBundleShortVersionString": "1.2.3",
            "LSMinimumSystemVersion": "13.0",
            "RTLocalASR": True, "RTWhisperBaselineVerified": True,
            "NSMicrophoneUsageDescription": "Microphone",
        }
        self.rows = [{"crate": "whisper-rs-sys-0.1", "files": ["notices/whisper-rs-sys-0.1/LICENSE"]}]
        self.smoke = b"\n".join([app.SMOKE, app.RESTART, app.STREAMED])
        self.launch_output = self.smoke + b"\n"
        self.access_output = b"Build 12 | Accessibility allowed | Helper passed\n"
        self.launch_status = 0
        self.launch_timeout = False
        self.replace_output = False
        self.owners = b""
        self.entitlements = plistlib.dumps({"com.apple.security.device.audio-input": True})
        self.builds = {"RealtimeDesktop": BUILD, "realtime-desktop": BUILD}
        self.bridge_status = 0
        self.host = (0, b"")
        self.fail = None

    def package(self, bad_entry=None, *, bridge=False):
        root = app.NAME + "/Contents/"
        with zipfile.ZipFile(self.zip, "w") as out:
            out.writestr(root + "Info.plist", plistlib.dumps(self.info))
            out.writestr(root + "MacOS/RealtimeDesktop", b"stub")
            out.writestr(root + "Helpers/realtime-desktop", b"stub")
            if bridge:
                out.writestr(root + "Helpers/LaunchBridge", b"stub")
            out.writestr(root + "Resources/Realtime.icns", b"icon")
            out.writestr(root + "Resources/third-party.json", json.dumps(self.rows))
            out.writestr(root + "Resources/notices/" + self.rows[0]["crate"] + "/LICENSE", b"notice")
            if bad_entry:
                out.writestr(bad_entry, b"forbidden")

    def modern_package(self):
        self.info.update(CFBundleVersion="32", RTLaunchBridge=True)
        self.access_output = b"Build 32 | Accessibility allowed | Helper passed\n"
        self.builds["LaunchBridge"] = BUILD
        self.package(bridge=True)

    def simulate(self, command, work, **options):
        self.cmds.append(command)
        if self.fail and self.fail in command:
            raise RuntimeError("private-user-supplied-path and raw diagnostic")
        if command[0] == "/usr/bin/ditto":
            with zipfile.ZipFile(command[-2]) as package:
                package.extractall(command[-1])
            # zipfile.extractall, unlike ditto, drops the executable mode.
            bridge = work / "extracted" / app.NAME / "Contents/Helpers/LaunchBridge"
            if bridge.is_file() and self.fail != "bridge_mode":
                bridge.chmod(0o755)
        if command[0] == "/usr/bin/lipo" and command[1].name == self.fail:
            return 1, None
        if "--probe" in command:
            bundle = work / "extracted" / app.NAME
            self.assertEqual(command, [bundle / "Contents/Helpers/LaunchBridge", "--probe", bundle])
            if self.launch_timeout:
                raise app.subprocess.TimeoutExpired(command, options["timeout"])
            return self.bridge_status, None
        if "--entitlements" in command:
            self.assertEqual(command, ["/usr/bin/codesign", "--display", "--entitlements", "-", "--xml",
                                       work / "extracted" / app.NAME / "Contents/MacOS/RealtimeDesktop"])
            self.assertEqual(options.get("capture"), "entitlements")
            return 0, self.entitlements
        if command[0] == "/usr/bin/vtool":
            self.assertEqual(command[:2], ["/usr/bin/vtool", "-show-build"])
            self.assertEqual(options.get("capture"), "deployment")
            return 0, self.builds[command[-1].name]
        if command[0] == "/usr/bin/open":
            bundle = work / "extracted" / app.NAME
            stdout, stderr = Path(command[4]), Path(command[6])
            access = command[-1] == "--check-access"
            self.assertEqual(command, ["/usr/bin/open", "-n", "-W", "--stdout", str(stdout),
                                       "--stderr", str(stderr), bundle, "--args",
                                       "--check-access" if access else "--smoke-test"])
            self.assertEqual(options, {"timeout": 12 if access else 45})
            self.assertFalse(stdout.samefile(stderr))
            for stream in (stdout, stderr):
                self.assertTrue(stream.is_absolute() and stream.parent == work)
                self.assertTrue(stream.is_file() and not stream.is_symlink())
                self.assertEqual(stream.stat().st_mode & 0o777, 0o600)
                self.assertEqual(stream.read_bytes(), b"")
            if self.replace_output:
                stdout.unlink()
            stdout.write_bytes(self.access_output if access else self.launch_output)
            stderr.write_bytes(b"raw diagnostic\n" + self.smoke)
            if self.launch_timeout:
                raise app.subprocess.TimeoutExpired(command, options["timeout"])
            return self.launch_status, None
        if command[0] == "/usr/sbin/lsof":
            contents = work / "extracted" / app.NAME / "Contents"
            bridge = contents / "Helpers/LaunchBridge"
            self.assertEqual(command, ["/usr/sbin/lsof", "-nP", "-t", "--",
                                       contents / "MacOS/RealtimeDesktop", contents / "Helpers/realtime-desktop"]
                             + ([bridge] if bridge.is_file() else []))
            self.assertEqual(options, {"timeout": 4, "capture": "owners"})
            return (0 if self.owners else 1), self.owners
        if "--smoke-test" in command:
            self.assertEqual(command[0], work / "extracted" / app.NAME / "Contents/MacOS/RealtimeDesktop")
            return 0, self.smoke
        if "--check-host" in command:
            return self.host
        if "--check-calculator" in command:
            self.assertNotIn("capture", options)
        return 0, None

    def probe(self, *args, failure=None):
        self.cmds.clear()
        output = io.StringIO()
        with patch.object(app.sys, "platform", "darwin"), \
                patch.object(app.platform, "mac_ver", return_value=("15.0", "", "")), \
                patch.object(app.platform, "machine", return_value="arm64"), \
                patch.object(app, "run", side_effect=self.simulate), contextlib.redirect_stdout(output):
            code = app.main([str(self.zip), *args])
        body = output.getvalue()
        self.assertNotIn("private-user", body)
        self.assertNotIn("raw diagnostic", body)
        self.assertNotIn(str(self.zip.parent), body)
        report = json.loads(body)
        self.assertEqual(report.get("failed_check"), failure, body)
        self.assertEqual(code, int(failure is not None))
        return report

    def test_preview_is_default_and_denied_access_is_explicit(self):
        self.package()
        self.host = 1, b"Accessibility denied."
        report = self.probe("--expect-local-asr")
        self.assertEqual(report["status"], "preview_passed")
        self.assertEqual(report["checks"]["restart"], "passed")
        self.assertEqual(report["checks"]["streamed_preview"], "passed")
        self.assertEqual(report["checks"]["launch_services"], "passed")
        smoke = [cmd for cmd in self.cmds if "--smoke-test" in cmd]
        self.assertEqual(len(smoke), 2)
        self.assertEqual(smoke[0][0].name, "RealtimeDesktop")
        self.assertEqual(smoke[1][0], "/usr/bin/open")
        for i in (4, 6):
            self.assertFalse(Path(smoke[1][i]).exists())
        self.assertEqual(report["checks"]["entitlements"], "passed")
        self.assertEqual(report["checks"]["deployment"], "passed")
        self.assertEqual(report["minimum_macos"], "13.0")
        contents = self.cmds[0][-1] / app.NAME / "Contents"
        self.assertEqual([cmd for cmd in self.cmds if "-show-build" in cmd], [
            ["/usr/bin/vtool", "-show-build", contents / "MacOS/RealtimeDesktop"],
            ["/usr/bin/vtool", "-show-build", contents / "Helpers/realtime-desktop"],
        ])
        self.assertEqual(report["checks"]["host"], "unavailable")
        self.assertFalse(any("--check-calculator" in cmd for cmd in self.cmds))
        self.probe("--require-host", failure="host")
        self.probe("--live-calculator", failure="host")
        self.assertFalse(any("--check-calculator" in cmd for cmd in self.cmds))
        self.host = 1, b"No WindowServer session. raw diagnostic"
        self.probe(failure="host")

    def test_newer_swift_or_helper_target_fails_even_on_a_newer_mac(self):
        self.package()
        # The simulated Mac runs 15.0, so smoke alone would accept 14.0.
        for executable in self.builds:
            with self.subTest(executable=executable):
                self.builds[executable] = BUILD.replace(b"minos 13.0", b"minos 14.0")
                self.probe(failure="deployment")
                self.assertFalse(any("--smoke-test" in cmd for cmd in self.cmds))
                self.builds[executable] = BUILD

    def test_modern_bridge_is_signed_checked_and_probed_before_preview(self):
        self.modern_package()
        report = self.probe()
        self.assertEqual(report["checks"]["launch_bridge"], "passed")
        bundle = self.cmds[0][-1] / app.NAME
        bridge = bundle / "Contents/Helpers/LaunchBridge"
        self.sign_tool.assert_any_call("--verify", "--strict", "-R",
                                       '=identifier "com.cdreetz.RealtimeDesktop.bridge"', bridge)
        probe = [bridge, "--probe", bundle]
        self.assertEqual([command for command in self.cmds if command[0] == bridge], [probe])
        for command in (["/usr/bin/lipo", bridge, "-verify_arch", "arm64"],
                        ["/usr/bin/vtool", "-show-build", bridge]):
            self.assertLess(self.cmds.index(command), self.cmds.index(probe))
        self.assertLess(self.cmds.index(probe), self.cmds.index([bundle / "Contents/MacOS/RealtimeDesktop",
                                                                "--smoke-test"]))
        # The bridge cannot attest the app's access status or smoke markers.
        self.assertEqual(sum("--smoke-test" in cmd for cmd in self.cmds), 2)
        self.assertTrue(any("--check-access" in cmd for cmd in self.cmds))

    def test_build_and_marker_cannot_hide_a_missing_or_unexpected_bridge(self):
        for build, flag, present in (
                ("32", None, False), ("33", False, False), ("32", True, False),
                ("32", "true", True), ("32", 1, True), ("31", False, False),
                ("31", None, True), ("31", True, False)):
            with self.subTest(build=build, flag=flag, present=present):
                self.info["CFBundleVersion"] = build
                self.info.pop("RTLaunchBridge", None)
                if flag is not None:
                    self.info["RTLaunchBridge"] = flag
                self.package(bridge=present)
                self.probe("--allow-legacy-smoke", failure="bundle")
                self.assertEqual(len(self.cmds), 1)
        self.info.pop("RTLaunchBridge")
        self.package(app.NAME + "/Contents/Helpers/LaunchBridge/")
        self.probe(failure="bundle")
        self.modern_package()
        self.fail = "bridge_mode"
        self.probe(failure="bundle")
        self.sign_tool.assert_not_called()

    def test_modern_panel_marker_required_before_probe(self):
        self.modern_package()
        self.info["CFBundleVersion"] = "33"
        for flag in (None, 1, False, "true"):
            if flag is not None:
                self.info["RTBridgePanelReady"] = flag
            self.package(bridge=True)
            self.probe(failure="bundle")
            self.assertFalse(any("--probe" in command for command in self.cmds))
        self.info["RTBridgePanelReady"] = True
        self.access_output = b"Build 33 | Accessibility allowed | Helper passed\n"
        self.package(bridge=True)
        self.assertEqual(self.probe()["checks"]["launch_bridge"], "passed")

    def test_bad_bridge_fails_before_any_app_launch(self):
        self.modern_package()

        def check(*args):
            if args[-1].name == "LaunchBridge":
                raise app.subprocess.CalledProcessError(1, args, output=b"raw diagnostic")

        for failure in ("signature", "architecture", "deployment"):
            with self.subTest(failure=failure):
                self.sign_tool.side_effect = check if failure == "signature" else None
                self.fail = "LaunchBridge" if failure == "architecture" else None
                self.builds["LaunchBridge"] = BUILD.replace(b"13.0", b"14.0") if failure == "deployment" else BUILD
                self.probe("--live-calculator", failure=failure)
                self.assertFalse(any("--probe" in cmd or "--smoke-test" in cmd or "--check-host" in cmd
                                     for cmd in self.cmds))

    def test_failed_probe_never_falls_back_to_launching_the_app_directly(self):
        self.modern_package()
        self.bridge_status = 4
        self.probe("--allow-legacy-smoke", "--live-calculator", failure="launch_bridge")
        self.assertEqual(sum("--probe" in cmd for cmd in self.cmds), 1)
        self.assertFalse(any("--smoke-test" in cmd or "--check-calculator" in cmd for cmd in self.cmds))

    def test_probe_timeout_cleanup_recognizes_the_extracted_bridge_only(self):
        self.modern_package()
        self.launch_timeout = True
        self.owners = b"70000001\n70000002\n"

        def executable(pid):
            root = self.cmds[0][-1] if pid == 70000001 else Path("/Applications")
            return root / app.NAME / "Contents/Helpers/LaunchBridge"

        with patch.object(app, "select") as events, patch.object(app.os, "kill") as kill, \
                patch.object(app, "executable_path", side_effect=executable):
            events.kqueue.return_value.control.side_effect = [[], [object()]]
            self.probe(failure="launch_bridge")
        kill.assert_called_once_with(70000001, app.signal.SIGTERM)

    def test_legacy_preview_is_only_for_an_unmarked_older_archive(self):
        self.info["CFBundleVersion"] = "31"
        self.access_output = b"Build 31 | Accessibility allowed | Helper passed\n"
        self.package()
        self.assertEqual(self.probe()["status"], "preview_passed")
        self.sign_tool.assert_not_called()
        self.assertFalse(any("--probe" in cmd for cmd in self.cmds))
        self.assertEqual(sum("-show-build" in cmd for cmd in self.cmds), 2)
        with patch.object(app.signing, "verify", return_value=True):
            self.probe("--require-notarized", failure="notarization")
        self.assertFalse(any("--smoke-test" in cmd or "stapler" in cmd for cmd in self.cmds))

        self.modern_package()
        self.smoke = self.launch_output = b"\n".join([app.SMOKE, app.RESTART])
        self.probe("--allow-legacy-smoke", failure="streamed_preview")
        self.assertFalse(any("--check-host" in cmd for cmd in self.cmds))

    def test_minimum_must_be_explicit_and_match_release_baseline(self):
        self.info.pop("LSMinimumSystemVersion")
        self.package()
        self.probe(failure="deployment")
        self.info["LSMinimumSystemVersion"] = "14.0"
        self.builds = {name: BUILD.replace(b"13.0", b"14.0") for name in self.builds}
        self.package()
        self.probe(failure="deployment")

    def test_deployment_requires_one_macos_build_record_per_binary(self):
        self.package()
        for invalid in (b"", b"raw diagnostic", BUILD + BUILD, BUILD + b"platform IOS\n",
                        BUILD.replace(b"MACOS", b"MACCATALYST"),
                        BUILD.replace(b"LC_BUILD_VERSION", b"LC_VERSION_MIN_MACOSX"),
                        BUILD.replace(b"minos 13.0", b"minos 13.0.1"),
                        BUILD.replace(b"minos 13.0", b"sdk 13.0")):
            self.builds["RealtimeDesktop"] = invalid
            self.probe(failure="deployment")
            self.assertFalse(any("--smoke-test" in cmd for cmd in self.cmds))
        self.fail = "/usr/bin/vtool"
        self.probe(failure="deployment")

    def test_explicit_calculator_follows_smoke_and_preflight(self):
        self.modern_package()
        with patch.object(app.signing, "verify", return_value=True) as verify:
            report = self.probe("--live-calculator", "--require-notarized")
        self.assertEqual(report["status"], "calculator_passed")
        self.assertEqual(report["checks"]["notarization"], "passed")
        bundle = self.cmds[0][-1] / app.NAME
        self.assertEqual(verify.call_args_list, [call(bundle), call(bundle, release=True)])
        self.assertEqual([cmd[-1] for cmd in self.cmds[-4:]],
                         ["--smoke-test", "--check-access", "--check-host", "--check-calculator"])
        self.fail = "--check-calculator"
        with patch.object(app.signing, "verify", return_value=True):
            self.probe("--live-calculator", failure="calculator")

    def test_mismatched_signers_block_release_before_any_launch(self):
        self.modern_package()
        with patch.object(app.signing, "verify", side_effect=[True, False]):
            self.probe("--require-notarized", failure="notarization")
        self.assertFalse(any("--smoke-test" in cmd or "--probe" in cmd or "stapler" in cmd for cmd in self.cmds))

    def test_shell_access_cannot_certify_finder_launch(self):
        self.package()
        for app_state, helper in [("needed", "unavailable"), ("needed", "passed"), ("allowed", "unavailable")]:
            self.access_output = f"Build 12 | Accessibility {app_state} | Helper {helper}\n".encode()
            result = self.probe()
            self.assertEqual(result["checks"]["host"], "passed")
            self.assertEqual(result["checks"]["app_access"], "unavailable")
            self.assertEqual(result["launch_services_access"], {"application": app_state, "helper": helper})
            for flag in ("--require-host", "--live-calculator"):
                self.probe(flag, failure="app_access")
                self.assertFalse(any("--check-calculator" in cmd for cmd in self.cmds))

    def test_access_output_must_be_exact_and_from_this_build(self):
        self.package()
        valid = self.access_output
        for data in (b"", b"raw diagnostic", valid.replace(b"12", b"11"),
                     valid + valid, b"raw diagnostic\n" + valid, self.smoke):
            self.access_output = data
            self.probe(failure="app_access")

    def test_calculator_requires_full_flag_before_any_process_can_run(self):
        self.package()
        for prefix in ("--l", "--live", "--live-c", "--live-calculato"):
            self.probe(prefix, failure="arguments")
            self.assertFalse(self.cmds)

    def test_authentication_requires_positive_smoke_marker(self):
        self.package()
        for old in [b"raw diagnostic", b"Native preview, authenticated stop and graceful shutdown passed"]:
            self.smoke = old
            self.probe("--live-calculator", failure="smoke")
            self.assertFalse(any("--check-host" in cmd for cmd in self.cmds))
        self.smoke = app.SMOKE
        self.fail = "--smoke-test"
        self.probe(failure="smoke")

    def test_original_preview_marker_alone_cannot_pass_restart_gate(self):
        self.package()
        for output in (app.SMOKE, app.SMOKE + b"\n" + app.RESTART + b"?"):
            self.smoke = output
            self.probe("--live-calculator", failure="restart")
            self.assertFalse(any("--check-host" in cmd for cmd in self.cmds))
            self.assertFalse(any("/usr/bin/open" in cmd for cmd in self.cmds))

    def test_both_launches_require_the_streamed_preview(self):
        self.package()
        current = self.smoke
        previous = b"\n".join([app.SMOKE, app.RESTART])
        self.smoke = previous
        self.probe("--live-calculator", failure="streamed_preview")
        self.assertFalse(any("/usr/bin/open" in cmd for cmd in self.cmds))
        self.probe("--allow-legacy-smoke", failure="launch_services")
        self.launch_output = previous
        result = self.probe("--allow-legacy-smoke")
        self.assertEqual(result["checks"]["streamed_preview"], "legacy_not_exercised")
        self.smoke = current
        for flags in ([], ["--allow-legacy-smoke"]):
            self.probe(*flags, failure="launch_services")
        self.launch_output = current
        result = self.probe("--allow-legacy-smoke")
        self.assertEqual(result["checks"]["streamed_preview"], "passed")

    def test_stream_marker_cannot_be_spoofed_or_duplicated_in_legacy_mode(self):
        self.package()
        for lines in ([app.STREAMED, app.SMOKE, app.RESTART],
                      [app.SMOKE, app.RESTART, app.STREAMED, app.STREAMED],
                      [app.SMOKE, app.RESTART, app.STREAMED + b"?"]):
            self.smoke = self.launch_output = b"\n".join(lines)
            self.probe("--allow-legacy-smoke", failure="streamed_preview")
            self.assertFalse(any("--check-host" in cmd for cmd in self.cmds))

    def test_launch_services_needs_its_own_fresh_positive_result(self):
        self.package()
        # The first smoke and even the second stderr contain all markers.
        for output in (b"", b"raw diagnostic", app.SMOKE, app.RESTART, self.smoke + b"?",
                       self.smoke + b"\n" + self.smoke, b"x" * 65536 + self.smoke):
            self.launch_output = output
            self.probe("--live-calculator", failure="launch_services")
            self.assertFalse(any("--check-host" in cmd for cmd in self.cmds))
        self.launch_output = self.smoke
        self.replace_output = True
        self.probe(failure="launch_services")
        self.replace_output = False
        self.launch_status = 1
        self.probe(failure="launch_services")

    def test_open_timeout_stops_only_this_extraction(self):
        self.package()
        self.launch_timeout = True
        self.owners = b"70000001\n70000001\n70000002\n70000003\n"
        seen = set()

        def executable(pid):
            contents = self.cmds[0][-1] / app.NAME / "Contents"
            if pid == 70000001:
                return contents / "MacOS/RealtimeDesktop"
            if pid == 70000002 and pid not in seen:
                seen.add(pid)
                return contents / "Helpers/realtime-desktop"
            return Path("/Applications") / app.NAME / "Contents/MacOS/RealtimeDesktop"

        with patch.object(app, "select") as events, patch.object(app.os, "kill") as kill, \
                patch.object(app, "executable_path", side_effect=executable):
            def queue():
                result = MagicMock()
                result.control.side_effect = [[], [], [object()]]
                return result
            events.kqueue.side_effect = queue
            self.probe(failure="launch_services")
        self.assertEqual(kill.call_args_list, [
            call(70000001, app.signal.SIGTERM), call(70000001, app.signal.SIGKILL),
        ])
        self.assertIn(70000002, seen)
        self.assertFalse(any("--check-host" in cmd for cmd in self.cmds))

    def test_smoke_and_bridge_probe_receive_no_model_paths_or_credentials(self):
        # Exercise run() itself. The archive tests mock that entire boundary.
        work = self.zip.parent
        inherited = {key: "private-value" for key in (
            "RT_LLAMA_SERVER", "RT_GGUF_MODEL", "RT_CHAT_API_KEY", "RT_WORKER_API_KEY",
            "OPENAI_API_KEY", "RT_WHISPER_MODEL", "RT_PIPER_MODEL", "DYLD_INSERT_LIBRARIES",
            "RT_REMOTE_BASE_URL", "RT_REMOTE_MODEL", "RT_REMOTE_API_KEY", "RT_REMOTE_PROFILE",
            "RT_REMOTE_TASKS", "RT_STATE_DIR",
        )}
        with patch.dict(app.os.environ, inherited), patch.object(app.subprocess, "Popen") as spawn:
            process = spawn.return_value.__enter__.return_value
            process.communicate.return_value = (app.SMOKE, b"")
            process.returncode = 0
            self.assertEqual(app.run(["launcher", "--smoke-test"], work, capture="smoke"), (0, app.SMOKE))
            app.run(["LaunchBridge", "--probe", work / app.NAME], work)
        self.assertEqual(spawn.call_count, 2)
        for invocation in spawn.call_args_list:
            self.assertEqual(invocation.kwargs["env"], {
                "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(work), "TMPDIR": str(work),
            })
            self.assertEqual(invocation.kwargs["stdin"], app.subprocess.DEVNULL)

    def test_launcher_requires_a_signed_boolean_audio_entitlement(self):
        self.package()
        for raw in (b"", b"raw diagnostic", plistlib.dumps({}),
                    plistlib.dumps({"com.apple.security.device.audio-input": False}),
                    plistlib.dumps({"com.apple.security.device.audio-input": "true"})):
            self.entitlements = raw
            self.probe("--require-notarized", failure="entitlements")
            self.assertFalse(any("--smoke-test" in cmd for cmd in self.cmds))

    def test_digest_paths_and_symlinks_rejected_before_extraction(self):
        self.package()
        self.probe("--sha256", "0" * 64, failure="archive")
        self.assertFalse(self.cmds)
        link = zipfile.ZipInfo(app.NAME + "/link")
        link.external_attr = 0o120777 << 16
        for entry in (app.NAME + "/../outside", link):
            self.package(entry)
            self.probe(failure="archive")
            self.assertFalse(self.cmds)

    def test_missing_cpu_audit_notice_or_signature_prevents_launch(self):
        self.info.pop("RTWhisperBaselineVerified")
        self.package()
        self.probe(failure="recognition")
        self.info["RTWhisperBaselineVerified"] = True
        self.rows[0]["files"].append("notices/whisper-rs-sys-0.1/missing")
        self.package()
        self.probe(failure="notices")
        self.fail = "/usr/bin/codesign"
        self.probe(failure="signature")
        self.assertFalse(any("--smoke-test" in cmd for cmd in self.cmds))

    def test_default_client_passes_without_local_asr_and_rejects_mixed_notices(self):
        self.info.pop("RTWhisperBaselineVerified")
        self.info.pop("RTLocalASR")
        self.rows.append({"crate": "serde-1", "files": []})
        self.package()
        self.probe("--expect-local-asr", failure="recognition")
        self.probe(failure="notices")
        self.rows = [{"crate": "serde-1", "files": ["notices/serde-1/LICENSE"]}]
        self.package()
        report = self.probe()
        self.assertFalse(report["local_asr"])
        self.assertEqual(report["status"], "preview_passed")
        self.assertEqual(report["checks"]["calculator"], "not_requested")

    def test_failed_archive_replacement_rolls_back_bundle_and_checksum(self):
        output = self.zip.parent
        stage = output / "new-build"
        stage.mkdir()
        for folder, value in [(output, "old"), (stage, "new")]:
            (folder / publish.APP).mkdir()
            (folder / publish.APP / "version").write_text(value)
            (folder / publish.ZIP).write_text(value)
        (output / publish.CHECKSUM).write_text("old checksum")
        replace = Path.replace

        def fail_archive(source, target):
            if source == stage / publish.ZIP:
                raise OSError("simulated failed archive replacement")
            return replace(source, target)

        with patch.object(Path, "replace", fail_archive), self.assertRaises(OSError):
            publish.publish(stage, output)
        self.assertEqual((output / publish.APP / "version").read_text(), "old")
        self.assertEqual((output / publish.ZIP).read_text(), "old")
        self.assertEqual((output / publish.CHECKSUM).read_text(), "old checksum")
        publish.publish(stage, output)
        self.assertEqual((output / publish.APP / "version").read_text(), "new")
        self.assertEqual((output / publish.ZIP).read_text(), "new")
        self.assertFalse((output / publish.CHECKSUM).exists())


if __name__ == "__main__":
    unittest.main()
