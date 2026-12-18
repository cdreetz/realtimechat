"""Offline regression tests. Never run a signing tool or submission command."""
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

import signing


APP = Path("/offline/Mac build/Realtime Desktop.app")
HELPER = APP / "Contents/Helpers/realtime-desktop"
BRIDGE = APP / "Contents/Helpers/LaunchBridge"
TEAM = b"TeamIdentifier=A1B2C3D4E5\n"


class Signing(unittest.TestCase):
    def setUp(self):
        self.metadata = {APP: TEAM, HELPER: TEAM, BRIDGE: TEAM}
        self.requirements = {}
        self.reject = None
        mock = patch.object(signing.subprocess, "run", side_effect=self.codesign)
        self.run_tool = mock.start()
        self.addCleanup(mock.stop)

    def codesign(self, argv, **kwargs):
        self.assertEqual(argv[0], "/usr/bin/codesign")
        self.assertTrue(kwargs["check"])
        self.assertEqual(kwargs["stdin"], subprocess.DEVNULL)
        self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
        self.assertEqual(set(kwargs["env"]), {"PATH", "LC_ALL"})
        item = argv[-1]
        if argv[1] == "--display":
            self.assertEqual(argv[2:-1], ["--verbose=4"])
            return subprocess.CompletedProcess(argv, 0, stdout=self.metadata[item])
        self.assertEqual(argv[1:4], ["--verify", "--strict", "-R"])
        self.assertEqual(len(argv), 6)
        self.requirements[item] = argv[4]
        if item == self.reject:
            raise subprocess.CalledProcessError(1, argv, output=b"private certificate name")
        return subprocess.CompletedProcess(argv, 0, stdout=b"")

    def test_ad_hoc_checks_stable_ids_without_demanding_a_team(self):
        self.metadata.clear()
        self.assertTrue(signing.verify(APP))
        self.assertEqual(self.requirements, {
            APP: '=identifier "com.cdreetz.RealtimeDesktop"',
            HELPER: '=identifier "com.cdreetz.RealtimeDesktop.helper"',
            BRIDGE: '=identifier "com.cdreetz.RealtimeDesktop.bridge"',
        })

    def test_release_binds_both_identifiers_and_both_leaf_certificates(self):
        self.assertTrue(signing.verify(APP, release=True))
        suffix = (' and anchor apple generic and certificate 1[field.1.2.840.113635.100.6.2.6] exists'
                  ' and certificate leaf[field.1.2.840.113635.100.6.1.13] exists'
                  ' and certificate leaf[subject.OU] = "A1B2C3D4E5"')
        self.assertEqual(self.requirements, {
            APP: '=identifier "com.cdreetz.RealtimeDesktop"' + suffix,
            HELPER: '=identifier "com.cdreetz.RealtimeDesktop.helper"' + suffix,
            BRIDGE: '=identifier "com.cdreetz.RealtimeDesktop.bridge"' + suffix,
        })

    def test_mixed_missing_ad_hoc_duplicate_or_unsafe_team_fails_closed(self):
        for item in (APP, HELPER, BRIDGE):
            for output in (b"TeamIdentifier=FFFFFFFFFF\n", b"", b"TeamIdentifier=not set\n",
                           TEAM + TEAM, TEAM + b"TeamIdentifier=\n", b"TeamIdentifier=ABCDE\n",
                           b'TeamIdentifier=AAAAAAAAAA" or always\n'):
                with self.subTest(item=item, output=output):
                    self.metadata = {APP: TEAM, HELPER: TEAM, BRIDGE: TEAM}
                    self.metadata[item] = output
                    self.assertFalse(signing.verify(APP, release=True))
                    self.assertFalse(self.requirements)

    def test_failure_of_either_code_requirement_blocks_both_modes(self):
        for self.reject in (APP, HELPER, BRIDGE):
            for release in (True, False):
                self.assertFalse(signing.verify(APP, release=release))

    def test_missing_tool_or_timeout_never_authorizes_release(self):
        for failure in (FileNotFoundError(), subprocess.TimeoutExpired("codesign", 60)):
            self.run_tool.side_effect = failure
            self.assertFalse(signing.verify(APP, release=True))

    def test_entrypoints_gate_archiving_and_submission(self):
        root = Path(__file__).parent
        build = (root / "build.sh").read_text()
        helper = build.index('--identifier com.cdreetz.RealtimeDesktop.helper "$contents/Helpers/realtime-desktop"')
        app = build.index('--entitlements "$src/Entitlements.plist" "$app"')
        check = build.index('python3 "$src/signing.py" "$app"')
        self.assertLess(helper, app)
        self.assertLess(build.index('--identifier com.cdreetz.RealtimeDesktop.bridge'), app)
        self.assertLess(app, check)
        self.assertLess(check, build.index("ditto -c"))
        release = (root / "release.sh").read_text()
        gate = release.index('python3 packaging/macos/signing.py --release "$app"')
        self.assertLess(gate, release.index("packaging/macos/smoke.sh"))
        self.assertLess(gate, release.index("xcrun notarytool submit"))


if __name__ == "__main__":
    unittest.main()
