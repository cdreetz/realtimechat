"""Offline installer checks. All apps, system tools and HOME are disposable."""
import os
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import unittest


NAME = "Realtime Desktop.app"
LAUNCHER = "Contents/MacOS/RealtimeDesktop"


class Installation(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.home = self.root / "home"
        self.home.mkdir()
        self.installed = self.home / "Applications" / NAME
        self.dist = self.root / "dist"
        self.marker = self.dist / ".voice-build"
        self.package = self.root / "packaging/macos"
        self.package.mkdir(parents=True)
        source = Path(__file__).resolve().parent
        for file in ("install.sh", "connect.py", "provision.py", "signing.py"):
            shutil.copyfile(source / file, self.package / file)
        # Exercise the real marker reader and app_identity, replacing only
        # native codesign responses in this isolated copy.
        shutil.copyfile(source / "try_voice.py", self.package / "fixture_voice.py")
        (self.package / "try_voice.py").write_text("""
from fixture_voice import *
import fixture_voice
def fake_tool(command):
    assert command[0] == '/usr/bin/codesign'
    rights = plistlib.dumps({'com.apple.security.device.audio-input': True})
    return subprocess.CompletedProcess(command, int('UNSIGNED' in os.environ), rights)
fixture_voice.local_tool = fake_tool
connect.signing._codesign = lambda *args: b''
""")
        tools = self.root / "tools"
        tools.mkdir()
        (tools / "python3").symlink_to(sys.executable)
        self.tools = tools
        self.tool("pgrep", 'exit "${RUNNING:-1}"')
        self.tool("ditto", 'cp -R "$1" "$2"')
        self.app(self.dist / NAME, "22", "root")

    def tool(self, name, script):
        path = self.tools / name
        path.write_text("#!/bin/sh\nset -eu\n" + script + "\n")
        path.chmod(0o700)

    def app(self, bundle, number, text):
        contents = bundle / "Contents"
        metadata = dict(CFBundleIdentifier="com.cdreetz.RealtimeDesktop",
                        CFBundleVersion=number, CFBundlePackageType="APPL",
                        CFBundleExecutable="RealtimeDesktop",
                        NSMicrophoneUsageDescription="Synthetic")
        paths = [bundle / LAUNCHER, contents / "Helpers/realtime-desktop"]
        if int(number) >= 33:
            metadata.update(RTLaunchBridge=True, RTBridgePanelReady=True)
            paths.append(contents / "Helpers/LaunchBridge")
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
            path.chmod(0o700)
        (contents / "Info.plist").write_bytes(plistlib.dumps(metadata))

    def install(self, *args, success=False, **env):
        result = subprocess.run(
            ["/bin/bash", self.package / "install.sh", *args], cwd=self.root,
            env=dict(HOME=str(self.home), PATH=f"{self.tools}:/usr/bin:/bin", **env),
            capture_output=True, text=True, timeout=10)
        self.assertEqual(result.returncode == 0, success, result)
        self.assertFalse(list(self.installed.parent.glob(".realtime-install.*")))
        return result.stdout if success else result.stderr

    def test_root_workflow_and_explicit_replacement(self):
        self.install("--selected", "22")
        self.install("--unknown")
        self.install(UNSIGNED="1")
        self.assertFalse(self.installed.exists())
        self.assertIn("Build 22", self.install(success=True))
        self.app(self.dist / NAME, "40", "new")
        self.install()
        self.install("--replace", RUNNING="0")
        self.install("--replace", RUNNING="2")
        self.assertEqual((self.installed / LAUNCHER).read_text(), "root")
        self.install("--replace", success=True)
        self.assertEqual((self.installed / LAUNCHER).read_text(), "new")

    def test_numbered_selection_requires_explicit_matching_build_and_replace(self):
        self.install(success=True)
        self.marker.write_bytes(b"40\n")
        self.app(self.dist / "Mac Build 40" / NAME, "40", "selected")
        self.assertIn("--selected 40", self.install("--replace"))
        self.install("--selected", "22", "--replace")
        self.install("--selected", "40")
        self.assertEqual((self.installed / LAUNCHER).read_text(), "root")
        self.install("--selected", "40", "--replace", success=True)
        self.assertEqual((self.installed / LAUNCHER).read_text(), "selected")
        self.assertEqual(self.marker.read_bytes(), b"40\n")

    def test_same_number_never_implies_same_artifact(self):
        self.marker.write_bytes(b"22")
        self.install()
        self.install("--selected", "22")  # Missing numbered copy.
        bundle = self.dist / "Mac Build 22" / NAME
        self.app(bundle, "28", "mislabeled")
        self.install("--selected", "22")
        self.app(bundle, "22", "different")
        self.install()
        self.install("--selected", "22", success=True)
        self.assertEqual((self.installed / LAUNCHER).read_text(), "different")

    def test_never_replace_an_installed_voice_pin_with_matching_number(self):
        self.marker.write_text("installed-v1 42 " + "a" * 64 + " 28\n")
        self.app(self.dist / "Mac Build 42" / NAME, "42", "different")
        self.app(self.installed, "42", "pinned")
        self.assertIn("--use-development", self.install("--replace", "--selected", "42"))
        self.assertEqual((self.installed / LAUNCHER).read_text(), "pinned")

    def test_unsafe_marker_never_falls_back(self):
        self.app(self.dist / "Mac Build 22" / NAME, "22", "selected")
        for value in (b"", b"022", b"22\n\n", b"../22", b"2" * 13):
            self.marker.write_bytes(value)
            self.install()
            self.install("--selected", "22")
        self.marker.write_bytes(b"22")
        self.marker.chmod(0o666)
        self.install("--selected", "22")
        self.marker.chmod(0o600)
        other = self.dist / "other"
        self.marker.rename(other)
        self.marker.symlink_to(other)
        self.install("--selected", "22")
        self.marker.unlink()
        os.link(other, self.marker)
        self.install("--selected", "22")
        self.marker.unlink()
        os.mkfifo(self.marker)
        self.install()
        self.assertFalse(self.installed.exists())

    def test_redirected_source_and_destination(self):
        self.marker.write_text("22")
        (self.dist / "Mac Build 22").symlink_to(self.dist)
        self.install("--selected", "22")
        self.marker.unlink()
        self.installed.parent.mkdir()
        self.installed.symlink_to(self.dist / NAME)
        self.install("--replace")
        self.assertTrue(self.installed.is_symlink())

    def test_selection_or_bundle_changed_during_copy(self):
        self.install(success=True)
        self.app(self.dist / "Mac Build 40" / NAME, "40", "selected")
        for mutation in ('echo 22 > dist/.voice-build',
                         'echo changed > "$2/Contents/Helpers/realtime-desktop"',
                         'echo changed > "$1/Contents/MacOS/RealtimeDesktop"'):
            self.marker.write_text("40")
            self.tool("ditto", 'cp -R "$1" "$2"\n' + mutation)
            self.install("--replace", "--selected", "40")
            self.assertEqual((self.installed / LAUNCHER).read_text(), "root")


if __name__ == "__main__":
    unittest.main()
