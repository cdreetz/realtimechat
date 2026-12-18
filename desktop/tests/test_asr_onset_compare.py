"""Offline checks for the diagnostic recognition metrics. No hardware required."""
from array import array
from hashlib import sha256
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_onset_compare as probe
import asr_onset_preview as preview


def prefix(n):
    return " ".join(probe.PAIR.split()[:n])


def pair(*updates, final=probe.PAIR, cutoff=5000):
    rows = [(3000 + i * 200, 72000 + i * 4800, s) for i, s in enumerate(updates)]
    return probe.assess("pair", rows + [(6500, None, final)], cutoff, 6000)


class Assessment(unittest.TestCase):
    def test_literal_growth_and_end_boundary(self):
        r = pair(prefix(10), prefix(12) + ".", final=probe.TARGETS[1] + "?")
        self.assertTrue(r["exact"] and r["literal_final"] and r["literal_growth"])
        self.assertEqual(r["growth_lead_ms"], 1800)
        self.assertEqual(r["commit_to_final_ms"], 500)
        self.assertFalse(pair(prefix(10), prefix(12), cutoff=3200)["lexical_growth"])

    def test_no_growth_across_revisions_or_an_empty_update(self):
        for earlier in ("", "hello", prefix(10).replace("two", "2")):
            with self.subTest(earlier=earlier):
                r = pair(prefix(10), earlier, prefix(12))
                self.assertFalse(r["lexical_growth"] or r["literal_growth"])
                self.assertIsNone(r["growth_lead_ms"])

        self.assertFalse(pair(prefix(12), prefix(12))["lexical_growth"])

    def test_punctuation_and_counts(self):
        r = pair(prefix(10) + ",", prefix(12), final=probe.PAIR.replace("and", ", and"))
        self.assertTrue(r["lexical_growth"] and r["exact"])
        self.assertFalse(r["literal_growth"] or r["literal_final"])
        for bad in ("too", "three", "two more", "ＴＷＯ"):
            self.assertFalse(pair(final=probe.PAIR.replace("two", bad))["exact"])

    def test_short_controls_require_correct_final(self):
        r = probe.assess("stop", [(640, 14400, "Stop"), (840, 19200, "Stop now!"),
                                   (1410, None, "stop now.")], 900, 1240)
        self.assertEqual(r["first_stop_partial_ms"], 840)
        self.assertTrue(r["exact"])
        self.assertNotIn("literal_growth", r)
        self.assertIsNone(probe.assess("stop", [(1410, None, "stop now")], 900, 1240)["first_stop_partial_ms"])
        self.assertFalse(probe.assess("stop", [(1410, None, "stop")], 900, 1240)["exact"])
        calc = probe.assess("calculator", [(5000, None, probe.gate.COMMAND)], 3800, 4300)
        self.assertTrue(calc["literal_final"])
        self.assertNotIn("first_stop_partial_ms", calc)
        with self.assertRaises(ValueError):
            probe.assess("calculator", [(4000, None, probe.gate.COMMAND)], 3800, 4300)

    def test_noise_is_deterministic_and_saturates(self):
        pcm = array("h", [32767, -32768] * 2048).tobytes()
        noisy = probe.room_noise(pcm)
        self.assertEqual(noisy, probe.room_noise(pcm))
        self.assertNotEqual(noisy, pcm)
        samples = array("h", noisy)
        self.assertGreater(min(samples[::2]), 32000)
        self.assertLess(max(samples[1::2]), -32000)

    def test_private_owner_only_audio_and_fixed_padding(self):
        data = bytes(probe.FRAME) + b"\xff\x7f"
        info = (len(data), 3, sha256(data).hexdigest())
        with tempfile.TemporaryDirectory() as d, patch.dict(probe.FIXTURES, stop=info):
            p = Path(d) / "clip.pcm"
            p.write_bytes(data)
            p.chmod(0o600)
            pcm, last = probe.fixture("stop", p)
            self.assertEqual((len(pcm), last), (3 * probe.FRAME, 1))
            p.chmod(0o644)
            with self.assertRaises(ValueError):
                probe.fixture("stop", p)
            p.chmod(0o600)
            p.write_bytes(bytes(len(data)))
            with self.assertRaises(ValueError):
                probe.fixture("stop", p)


class Controller(unittest.TestCase):
    def test_identical_clips_and_balanced_first_arms(self):
        cases = list(preview.schedule())
        self.assertEqual(len(cases), 6)
        self.assertEqual({(n, offset) for n, offset, _ in cases},
                         {(n, offset) for n in ("single", "pair") for offset in (0, 40, 80)})
        for arm in probe.ARMS:
            self.assertEqual(sum(arms[0] == arm for _, _, arms in cases), 3)
        original = bytes(278400)
        with patch.object(probe, "fixture", return_value=(original + bytes(960), 200)):
            self.assertEqual(preview.clip("pair", None), original)

    def test_missed_growth_does_not_erase_action_or_leak_text(self):
        class Process:
            pid = 1

            def poll(self):
                return None

        async def fail(args, audio, row, token, port, verify):
            row.update(early=True, transcript="secret", pair_operations=1)
            raise preview.early.Check("No verified action while still speaking.")

        with patch.object(preview.early.layout, "preview", fail), patch.object(probe.wire, "listener", return_value=9):
            result = preview.preview_trial(None, (Process(), 9042, 9, "private", None), b"")
        self.assertEqual(result, dict(early=True, passed=False, failure="no_confirmed_growth", pair_operations=1))


if __name__ == "__main__":
    unittest.main()
