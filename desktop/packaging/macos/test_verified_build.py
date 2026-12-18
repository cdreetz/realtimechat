"""Only temporary files, synthetic archives and simulated macOS tools."""
from hashlib import sha256
import os
from pathlib import Path
import plistlib
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verified_build as target
from verified_build import acceptance, provision, voice


def contents(number):
    info = dict(CFBundleIdentifier="com.cdreetz.RealtimeDesktop", CFBundleExecutable="RealtimeDesktop",
                CFBundlePackageType="APPL", CFBundleVersion=number, NSMicrophoneUsageDescription="Voice")
    items = {"MacOS/RealtimeDesktop": b"launcher", "Helpers/realtime-desktop": b"helper",
             "Resources/icon": b"original"}
    if number != "28":
        info.update(RTLaunchBridge=True, RTBridgePanelReady=True)
        items["Helpers/LaunchBridge"] = b"bridge"
    items["Info.plist"] = plistlib.dumps(info)
    return items


class Selection(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.dist = Path(work.name).resolve() / "dist"
        self.dist.mkdir(mode=0o700)
        self.marker = self.dist / ".voice-build"
        self.marker.write_text("28\n")
        self.old = self.dist / "Mac Build 28" / acceptance.NAME / "Contents"
        self.new = self.dist / "Mac Build 42"
        self.app = self.new / acceptance.NAME / "Contents"
        self.archive = self.dist / "RealtimeDesktop-42-macOS.zip"
        for name, data in contents("28").items():
            path = self.old / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            path.chmod(0o644 if name == "Info.plist" else 0o755)
        self.root = self.dist / acceptance.NAME
        self.root.mkdir()
        (self.root / "authorized").write_text("unchanged")
        self.tools = Mock(side_effect=self.tool)
        self.unpack = Mock(side_effect=self.extract)
        self.sign = Mock(return_value=True)
        self.publish = Mock(side_effect=self.exclusive)
        pins = {name: sha256((self.old / name).read_bytes()).hexdigest() for name in target.ROLLBACK}
        for mock in (patch.object(sys, "platform", "darwin"),
                     patch.object(voice, "DIST", self.dist),
                     patch.object(target, "ARCHIVES", {}),
                     patch.object(target, "ROLLBACK", pins),
                     patch.object(voice, "local_tool", self.tools),
                     patch.object(acceptance, "check", self.unpack),
                     patch.object(voice.connect.signing, "verify", self.sign),
                     patch.object(target, "_publish", self.publish),
                     patch.object(voice, "running_pids", side_effect=AssertionError("process query")),
                     patch.object(provision, "prime", side_effect=AssertionError("network"))):
            mock.start()
            self.addCleanup(mock.stop)
        self.package(contents("42"))

    def package(self, files):
        with zipfile.ZipFile(self.archive, "w") as z:
            for name, data in files.items():
                z.writestr(acceptance.NAME + "/Contents/" + name, data)
        target.ARCHIVES["42"] = sha256(self.archive.read_bytes()).hexdigest()

    def tool(self, args):
        self.assertEqual(args[0], "/usr/bin/codesign")
        self.assertIn(args[1], ("--verify", "--display"))
        return Mock(returncode=0, stdout=plistlib.dumps({"com.apple.security.device.audio-input": True}))

    def extract(self, args, work, *, timeout):
        self.assertEqual(args[:3], ["/usr/bin/ditto", "-x", "-k"])
        archive, destination = args[3:]
        self.assertEqual(archive.parent, work)
        self.assertEqual(destination.parent, work)
        self.assertNotEqual(archive, self.archive)
        with zipfile.ZipFile(archive) as z:
            z.extractall(destination)
        for path in (destination / acceptance.NAME / "Contents").glob("*/*"):
            path.chmod(0o755)

    def exclusive(self, stage, destination):
        self.assertEqual(destination, self.new)
        if os.path.lexists(destination):
            raise FileExistsError
        stage.rename(destination)

    def failed(self, number="42"):
        before = self.marker.read_bytes() if self.marker.exists() else None
        with self.assertRaises(provision.Failure):
            target.select(number)
        self.assertEqual(self.marker.read_bytes() if self.marker.exists() else None, before)
        self.assertEqual(list(self.dist.glob(".voice-stage-*")), [])

    def test_publish_repeat_rollback_leaves_running_and_other_copies_alone(self):
        old = self.old.stat().st_ino
        self.assertIn("Build 42", target.select("42"))
        self.assertEqual(voice.selection(), voice.Selection("42"))
        self.assertEqual(voice.selected_bundle("42"), self.app.parent)
        self.assertGreaterEqual(self.sign.call_count, 2)
        current = self.app.stat().st_ino
        target.select("42")
        self.publish.assert_called_once()
        self.assertEqual(self.app.stat().st_ino, current)
        self.assertIn("Build 28", target.select("28"))
        self.assertEqual(voice.selected_bundle("28"), self.old.parent)
        self.assertEqual(self.old.stat().st_ino, old)
        self.assertEqual(self.app.stat().st_ino, current)
        self.assertEqual((self.root / "authorized").read_text(), "unchanged")
        self.assertEqual(list(self.dist.glob(".voice-stage-*")), [])

    def test_bad_arguments_and_prior_selections_fail_before_extract(self):
        for number in (None, 42, "042", "42\n", "../42", "29", "22", "installed"):
            self.failed(number)
        for previous in ("22\n", "9999\n", "installed-v1 42 " + "a" * 64 + " 28\n"):
            self.marker.write_text(previous)
            self.failed()
        self.marker.unlink()
        self.failed()
        self.unpack.assert_not_called()
        self.publish.assert_not_called()

    def test_lock_and_permissions(self):
        with voice.voice_lock():
            self.failed()
        self.dist.chmod(0o777)
        self.failed()
        self.dist.chmod(0o700)
        self.archive.chmod(0o666)
        self.failed()
        self.unpack.assert_not_called()

    def test_hash_and_schema_checked_on_private_copy(self):
        self.archive.write_bytes(self.archive.read_bytes() + b"bad")
        self.failed()
        self.package(dict(contents("42"), **{"../../outside": b"bad"}))
        self.failed()
        self.unpack.assert_not_called()
        self.assertFalse(self.new.exists())

    def test_bad_version_missing_bridge_or_bad_signatures_do_not_publish(self):
        self.package(contents("43"))
        self.failed()
        files = contents("42")
        del files["Helpers/LaunchBridge"]
        self.package(files)
        self.failed()
        self.package(contents("42"))
        self.sign.return_value = False
        self.failed()
        self.sign.return_value = True
        self.tools.side_effect = None
        self.tools.return_value = Mock(returncode=1)
        self.failed()
        self.publish.assert_not_called()

    def test_rejects_changed_resource_and_symlinks_without_replacing(self):
        target.select("42")
        target.select("28")
        resource = self.app / "Resources/icon"
        resource.write_bytes(b"changed")
        self.failed()
        self.assertEqual(resource.read_bytes(), b"changed")
        resource.unlink()
        resource.symlink_to(self.old / "Resources/icon")
        self.failed()
        self.assertTrue(resource.is_symlink())
        self.publish.assert_called_once()

    def test_rollback_only_to_exact_existing_tree(self):
        target.select("42")
        for name in target.ROLLBACK:
            path = self.old / name
            before = path.read_bytes()
            path.write_bytes(before + b"changed")
            self.failed("28")
            path.write_bytes(before)
        self.old.rename(self.old.with_name("removed"))
        self.failed("28")
        self.unpack.assert_called_once()

    def test_racing_destination_and_marker(self):
        def race(stage, destination):
            destination.mkdir()
            self.exclusive(stage, destination)
        self.publish.side_effect = race
        self.failed()
        self.assertEqual(list(self.new.iterdir()), [])
        self.new.rmdir()

        def switch(stage, destination):
            self.exclusive(stage, destination)
            self.marker.write_text("22\n")
        self.publish.side_effect = switch
        with self.assertRaises(provision.Failure):
            target.select("42")
        self.assertEqual(self.marker.read_text(), "22\n")


if __name__ == "__main__":
    unittest.main()
