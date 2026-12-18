"""Fault-injection checks for the packaged files, independent of a Rust build."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tarfile
import tempfile
import unittest

from verify import verify


class ArchiveTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name) / "package"
        self.stage.mkdir()
        self.archive = self.stage.with_suffix(".tar.gz")
        self.manifest = json.dumps({"sha256": {
            "realtime-desktop": sha256(b"executable").hexdigest()
        }}).encode()
        (self.stage / "manifest.json").write_bytes(self.manifest)

    def package(self, binary=b"executable", mode=0o755, duplicate=False, manifest=None):
        with tarfile.open(self.archive, "w:gz") as package:
            def add(name, data, permissions):
                entry = tarfile.TarInfo("package/" + name)
                entry.mode = permissions
                entry.size = len(data)
                package.addfile(entry, BytesIO(data))

            add("manifest.json", manifest or self.manifest, 0o644)
            if binary is not None:
                add("realtime-desktop", binary, mode)
            if duplicate:
                add("realtime-desktop", binary, mode)

    def test_complete(self):
        self.package()
        verify(self.archive, self.stage)

    def test_changed_binary_or_replaced_manifest(self):
        for options in ({"binary": b"changed"}, {"manifest": b"{}"}):
            with self.subTest(options=options):
                self.package(**options)
                with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                    verify(self.archive, self.stage)

    def test_missing_duplicate_or_nonexecutable_program(self):
        for options in ({"binary": None}, {"duplicate": True}, {"mode": 0o644}):
            with self.subTest(options=options):
                self.package(**options)
                with self.assertRaises(ValueError):
                    verify(self.archive, self.stage)


if __name__ == "__main__":
    unittest.main()
