"""Offline tests. No recording, service or device needed."""
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_onsets as p


def transcript(text, final=False, segment=1, **fields):
    return json.dumps(dict(type="transcript", text=text, final=final, segment=segment, **fields))


class Scoring(unittest.TestCase):
    def test_stable_left_requires_two_different_literal_observations(self):
        evidence = p.Evidence(True)
        for i, text in enumerate((p.LEFT + ".", p.LEFT + ".", p.AND + "...", p.AND,
                                  p.AND + " e", p.AND + " explain")):
            self.assertFalse(evidence.observe(transcript(text), i * 20, False))
        row = evidence.row
        self.assertEqual(row["left"], 5)
        self.assertEqual(row["stable_left"], 4)
        self.assertEqual(row["first_stable_left_ms"], 40)
        self.assertEqual(row["first_dangling_ms"], 40)
        self.assertEqual(row["first_bare_and_ms"], 60)
        self.assertEqual(row["bare_after_left"], 1)
        self.assertEqual([v[1] for v in row["trace"]],
                         ["left", "left", "dangling", "bare_and", "suffix", "topic"])
        self.assertFalse(row["trace"][1][3])

    def test_withheld_revision_breaks_raw_pair_and_unsafe_latches(self):
        e = p.Evidence(True)
        for i, text in enumerate((p.LEFT, p.AND + " x-ray.", p.AND, p.LEFT,
                                  p.AND + " unrelated secret", p.LEFT, p.AND)):
            e.observe(transcript(text), i, False)
        row = e.row
        self.assertEqual(row["held"], 1)
        self.assertEqual(row["unsafe"], 1)
        self.assertEqual(row["nonliteral_tail"], 2)
        self.assertEqual(row["first_stable_left_ms"], 3)
        self.assertEqual(row["first_bare_after_left_ms"], 2)
        self.assertEqual(row["bare_after_left"], 1)
        self.assertNotIn("secret", json.dumps(row))
        self.assertNotIn("x-ray", json.dumps(row))
        self.assertNotIn("calculator", json.dumps(row))
        self.assertEqual(p.classify("Open Cali.", 16)[1], "unsafe")
        self.assertEqual(p.classify("Open calculation", 0)[1], "held")

    def test_late_and_final_never_promote_a_partial(self):
        e = p.Evidence(False)
        e.observe(transcript(p.LEFT), 10, False)
        e.observe(transcript(p.AND), 20, True)
        self.assertTrue(e.observe(transcript(p.relay.COMMAND + ",", True), 30, True))
        self.assertTrue(e.row["normalized_exact"])
        self.assertFalse(e.row["exact_final"])
        self.assertFalse(e.row["verbatim_final"])
        self.assertEqual(e.row["late"], 1)
        self.assertIsNone(e.row["first_stable_left_ms"])
        self.assertIsNone(e.row["first_bare_and_ms"])
        self.assertNotIn("trace", e.row)
        other = p.Evidence(False)
        other.observe(transcript(p.relay.COMMAND.lower(), True), 40, True)
        summary = p.totals([e.row, other.row])
        self.assertEqual(summary["normalized_exact"], 2)
        self.assertEqual(summary["exact_final"], 1)
        self.assertEqual(summary["verbatim_final"], 0)
        self.assertEqual(summary["left_trials"], 1)

    def test_bad_frames_and_premature_final(self):
        e = p.Evidence(True)
        for value in (b"binary", transcript("a", segment=2), transcript("a", segment=True),
                      transcript("a", final=1), transcript("a", final=True), transcript(["a"])):
            with self.assertRaises(ValueError):
                e.observe(value, 0, False)
        for n in range(64):
            e.observe(transcript(p.LEFT), n, False)
        with self.assertRaises(ValueError):
            e.observe(transcript(p.LEFT), 100, False)

    def test_sample_progress_optional_only_on_valid_partials(self):
        e = p.Evidence(True)
        for fields in ({"decoded_samples": 0}, {"decoded_samples": True}, {"decoded_samples": "1"},
                       {"decoded_samples": 1.0}, {"decoded_samples": None}, {"decoded_samples": -1},
                       {"decoded_samples": 600001}, {"decoded_samples": 1, "extra": 2}):
            with self.assertRaises(ValueError):
                e.observe(transcript(p.LEFT, **fields), 10, False, sent_samples=700000)
        with self.assertRaises(ValueError):
            e.observe(transcript(p.LEFT, decoded_samples=481), 10, False, sent_samples=480)
        with self.assertRaises(ValueError):
            e.observe(transcript(p.LEFT, True, decoded_samples=1), 20, True, sent_samples=480)
        e.observe(transcript(p.LEFT), 30, False)
        e.observe(transcript(p.LEFT, decoded_samples=14400), 40, False, sent_samples=14880)
        e.observe(transcript(p.LEFT, decoded_samples=19200), 50, True, sent_samples=24000)
        e.observe(transcript(p.relay.COMMAND, True), 60, True)
        self.assertEqual(e.row["decoded_samples"], [None, 14400, 19200])
        self.assertEqual(e.row["changed"], 1)


class ClockSocket:
    def __init__(self):
        self.now = 0
        self.sent = []
        self.incoming = [(0.611, transcript(p.LEFT, decoded_samples=14400)),
                         (0.809, transcript(p.AND, decoded_samples=19200))]

    def send(self, data):
        self.sent.append((self.now, data))
        if isinstance(data, str) and json.loads(data) == p.relay.COMMIT:
            self.incoming.append((self.now + 0.175, transcript(p.relay.COMMAND + ".", True)))

    def recv(self, timeout):
        if self.incoming and self.incoming[0][0] <= self.now + timeout:
            self.now, packet = self.incoming.pop(0)
            return packet
        self.now += timeout
        raise TimeoutError


class Pacing(unittest.TestCase):
    def test_requires_pinned_bytes_and_preserves_real_segment_size(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "clip"
            pcm = bytes([1]) * p.SIZE
            path.write_bytes(pcm)
            with self.assertRaises(ValueError):
                p.recording(path)
            with patch.object(p, "CLIP", sha256(pcm).hexdigest()):
                clip = p.recording(path)
            self.assertEqual(clip, pcm + bytes(209280 - p.SIZE))

    def test_simulated_socket_reads_during_pacing_at_every_phase(self):
        for offset in p.OFFSETS:
            clock = ClockSocket()
            clip = bytes([1]) * 209280
            with (patch.object(p, "monotonic", lambda: clock.now),
                  patch.object(p.gw, "monotonic", lambda: clock.now),
                  patch.object(p.gw, "speech", return_value=nullcontext(clock)) as socket):
                row = p.phase({}, clip, offset, True)
            socket.assert_called_once_with({}, "intent=transcription")
            self.assertEqual(json.loads(clock.sent[0][1]), p.relay.UPDATE)
            self.assertEqual(json.loads(clock.sent[-1][1]), p.relay.COMMIT)
            frames = clock.sent[1:-1]
            self.assertEqual(b"".join(frame for _, frame in frames), bytes(48 * offset) + clip)
            for i, (at, data) in enumerate(frames):
                self.assertAlmostEqual(at, i * 0.02)
                self.assertEqual(len(data), 960)
            self.assertEqual(row["first_left_ms"], 611)
            self.assertEqual(row["first_stable_left_ms"], 809)
            self.assertEqual(row["decoded_samples"], [14400, 19200])
            self.assertEqual(row["commit_ms"], 4340 + offset)
            self.assertEqual(row["commit_to_final_ms"], 175)
            self.assertTrue(row["verbatim_final"])
            self.assertEqual(row["max_lag_ms"], 0)


if __name__ == "__main__":
    unittest.main()
