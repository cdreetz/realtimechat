"""Offline synthetic checks. Run with python -I -B tests/test_vision_overlap.py."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vision_overlap as probe


class Alignment(unittest.TestCase):
    def test_subframe_shift_preserves_pcm_and_frame_count(self):
        from recognition_phase import align, SHIFTS
        for samples in (24000, 24001, 24239, 24479):
            pcm = b"\x01\x02" * samples
            baseline = align(pcm, 0)
            for ms in SHIFTS:
                audio = align(pcm, ms)
                self.assertEqual(len(audio), len(baseline))
                self.assertEqual(len(audio) % 960, 0)
                start = (120 + ms) * 48
                self.assertEqual(audio[:start], bytes(start))
                self.assertEqual(audio[start:start + len(pcm)], pcm)
                tail = audio[start + len(pcm):]
                self.assertGreaterEqual(len(tail), 225 * 48)
                self.assertFalse(any(tail))
        for bad in (-5, 1, 20):
            with self.assertRaises(ValueError):
                align(pcm, bad)


class Transcript(unittest.TestCase):
    def test_unchanged_pass_rule_and_sanitized_word_edits(self):
        for text, category, count in (
            ("What’s the capital of France?", "match", 0),
            ("WHAT IS THE CAPITAL OF FRANCE.", "punctuation", 0),
            ("What is the capital of Placeholder?", "substitution", 1),
            ("What is capital of France?", "omission", 1),
            ("What is the capital of of France?", "duplication", 1),
            (probe.gw.QUESTION * 2, "duplication", 6),
            ("Placeholder what is the capital of France?", "insertion", 1),
            ("What is capital of Placeholder?", "mixed", 2),
            ("", "empty", 6),
        ):
            with self.subTest(category=category):
                row = probe.score_asr(text)
                self.assertEqual(row["asr_match"], count == 0)
                self.assertEqual(row["asr_result"], category)
                self.assertEqual(sum(row["asr_edits"].values()), count)
                self.assertNotIn("placeholder", json.dumps(row).lower())
        self.assertTrue(probe.score_asr("What is the capital of France")["asr_punctuation_changed"])


class Seeds(unittest.TestCase):
    pcm = b"\x00\x02\x00\xfe" * 12000
    digest = sha256(pcm).hexdigest()

    def setUp(self):
        private = tempfile.TemporaryDirectory()
        self.addCleanup(private.cleanup)
        self.root = Path(private.name).resolve()
        self.path = self.root / "example.seed"

    def test_capture_is_exclusive_and_replay_requires_external_pin(self):
        probe.capture_seed(self.path, self.pcm)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            probe.capture_seed(self.path, self.pcm * 2)
        self.assertEqual(probe.load_seed(self.path, self.digest), self.pcm)
        for pin in (None, "", "f" * 64, self.digest + "\n"):
            with self.assertRaises(ValueError):
                probe.load_seed(self.path, pin)
        self.path.write_bytes(probe.SEED + self.pcm * 2)
        with self.assertRaises(ValueError):
            probe.load_seed(self.path, self.digest)

    def test_reject_unsafe_file_and_parent(self):
        probe.capture_seed(self.path, self.pcm)
        self.path.chmod(0o644)
        with self.assertRaises(ValueError):
            probe.load_seed(self.path, self.digest)
        self.path.chmod(0o600)
        with patch.object(probe.os, "geteuid", side_effect=[os.geteuid(), os.geteuid() + 1]):
            with self.assertRaises(ValueError):
                probe.load_seed(self.path, self.digest)
        for name in ("symbolic", "hard", "pipe"):
            path = self.root / name
            if name == "symbolic":
                path.symlink_to(self.path)
            elif name == "hard":
                os.link(self.path, path)
            else:
                os.mkfifo(path, 0o600)
            with self.assertRaises(ValueError):
                probe.load_seed(path, self.digest)
            with self.assertRaises(FileExistsError):
                probe.capture_seed(path, self.pcm)
            path.unlink()
        parent = self.root / "link"
        parent.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(OSError):
            probe.load_seed(parent / self.path.name, self.digest)
        self.root.chmod(0o755)
        with self.assertRaises(ValueError):
            probe.load_seed(self.path, self.digest)
        with self.assertRaises(ValueError):
            probe.capture_seed(self.root / "other", self.pcm)

    def test_reject_unmarked_silent_odd_short_and_oversized(self):
        probe.capture_seed(self.path, self.pcm)
        self.path.write_bytes(self.pcm)
        with self.assertRaises(ValueError):
            probe.load_seed(self.path, self.digest)
        for pcm in (bytes(len(self.pcm)), self.pcm[:-1], self.pcm[:16], self.pcm * 6):
            self.path.write_bytes(probe.SEED + pcm)
            with self.assertRaises(ValueError):
                probe.load_seed(self.path, sha256(pcm).hexdigest())

    @unittest.skipUnless(sys.platform == "linux", "Linux-only probe")
    def test_capture_on_miss_and_replay_without_new_seed_request(self):
        def missed(_auth, pcm, _body, row):
            self.assertEqual(pcm, self.pcm)
            row.update(probe.score_asr("What is capital of France?"))

        def run(*args):
            output = StringIO()
            with patch.object(sys, "argv", ["script", *args]), redirect_stdout(output):
                self.assertEqual(probe.main(), 1)
            return json.loads(output.getvalue())

        with (patch.object(probe.signal, "signal"), patch.object(probe.signal, "alarm"),
              patch.object(probe.logging, "disable"),
              patch.object(probe.targets, "fixtures", return_value=[("", b"", {}, ())]),
              patch.object(probe.gw, "ready", return_value={}) as ready,
              patch.object(probe.gw, "voice", return_value=self.pcm) as voice,
              patch.object(probe, "overlap", side_effect=missed),
              patch.object(probe, "cancel") as cancel):
            capture = run("--capture-seed", str(self.path))
            self.assertTrue(capture["seed_captured"])
            self.assertEqual(capture["stage"], "asr_mismatch")
            replay = run("--load-seed", str(self.path), "--seed-sha256", capture["pcm_sha256"])
            self.assertEqual(replay["seed_source"], "replay")
            self.assertEqual(replay["runs"], capture["runs"])
            failed = run("--load-seed", str(self.path), "--seed-sha256", "0" * 64)
            self.assertEqual(failed["stage"], "seed_load")
            self.assertEqual(ready.call_count, 2)
            self.assertEqual(voice.call_count, 1)
            self.assertEqual(cancel.call_count, 2)


if __name__ == "__main__":
    unittest.main()
