"""Offline cancellation scoring checks. No gateway, weights or recording needed."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import asr_cancel_compare as probe


def pair(*times, exact=(True, True)):
    a = dict(exact=exact[0], decode_ms=900, commit_to_final_ms=300, final_decode_ms=280, partials=10)
    b = dict(a, exact=exact[1], decode_ms=800, commit_to_final_ms=320, partials=11)
    return a, b, [dict(samples=14400 + i * 14400, baseline_ms=x, candidate_ms=y)
                  for i, (x, y) in enumerate(times)]


class Interpretation(unittest.TestCase):
    def summary(self, mode, pairs):
        with patch.object(probe, "report") as emit:
            ok = probe.summarize(mode, pairs)
        emit.assert_called_once()
        result = emit.call_args.kwargs
        self.assertEqual(result["mode"], mode)
        self.assertEqual(result["exact_finals"], ok)
        return result

    def test_no_match_single_run_and_partial_evidence(self):
        good = pair((120, 60))
        self.assertEqual(self.summary("paced", [pair(), pair()])["status"], "no_matched_stale_cut")
        for cases in ([good], [good, pair()], [good, pair((110, 120))],
                      [good, pair((200, 161))], [good, pair((30, 21))],
                      [good, pair((100, 40), (50, 45))]):
            with self.subTest(cases=cases):
                self.assertEqual(self.summary("jitter", cases)["status"], "inconclusive")

    def test_repeated_cut_reduction_can_coexist_with_slower_final(self):
        result = self.summary("jitter", [pair((50, 40)), pair((200, 160))])
        self.assertEqual(result["status"], "matched_stale_decodes_shorter")
        self.assertEqual(result["matched_pairs"], 2)
        self.assertEqual(result["candidate_minus_baseline_median"], {
            "decode_ms": -100, "commit_to_final_ms": 20, "final_decode_ms": 0, "partials": 1})

    def test_any_wrong_final_overrides_timing(self):
        for exact in ((True, False), (False, True)):
            result = self.summary("paced", [pair((600, 400)), pair((610, 300), exact=exact)])
            self.assertFalse(result["exact_finals"])
            self.assertEqual(result["status"], "recognition_failed")

    def test_jitter_uses_only_first_eligible_cut_and_never_a_commit(self):
        def row(index, samples, pending, superseded=False):
            return {"pass": index, "samples": samples, "pending_samples": pending,
                    "stale": pending > 12000, "superseded": superseded,
                    "decode_ms": index * 100, "queue_ms": 0}

        rows = [row(1, 14400, 12480), row(2, 26880, 12960),
                row(3, 39840, 12480, True), row(4, 52320, 0)]
        server = (SimpleNamespace(pid=1, poll=lambda: None), 9042, "owned", "fake", None)
        with (patch.object(probe.socket, "create_connection") as dial,
              patch.object(probe.wire, "listener", return_value="owned"),
              patch.object(probe, "connect"), patch.object(probe, "trace", return_value=rows),
              patch.object(probe, "transmit", side_effect=lambda *_: ([], {}))):
            paced, cuts = probe.trial(server, b"", "paced", 1)
            dial.return_value.__enter__.return_value.settimeout.assert_called_once_with(None)
            self.assertEqual(cuts, {14400: 100, 26880: 200})
            self.assertEqual((paced["stale"], paced["superseded"]), (2, 1))
            self.assertEqual(probe.trial(server, b"", "jitter", 1)[1], {14400: 100})
            for first in (row(1, 14400, 12001), row(1, 14880, 12480), row(1, 14400, 12480, True)):
                rows[0] = first
                self.assertEqual(probe.trial(server, b"", "jitter", 1)[1], {})


class InputEvidence(unittest.TestCase):
    def replay(self, mode, final):
        now = [0.]
        sent = []
        ws = MagicMock()
        ws.send.side_effect = lambda data: sent.append((round(now[0] * 1000), data))
        ws.recv.return_value = json.dumps(dict(type="transcript", final=True, segment=1, text=final))
        audio = b"".join(bytes([i]) * probe.FRAME for i in range(60))
        with (patch.object(probe, "monotonic", lambda: now[0]),
              patch.object(probe, "sleep", lambda delay: now.__setitem__(0, now[0] + delay))):
            _, result = probe.transmit(ws, audio, mode)
        self.assertEqual(json.loads(sent[0][1]), probe.wire.UPDATE)
        self.assertEqual(json.loads(sent[-1][1]), probe.wire.COMMIT)
        self.assertEqual(b"".join(data for _, data in sent[1:-1]), audio)
        return [ms for ms, _ in sent[1:-1]], result

    def test_same_audio_same_commit_time_but_deliberate_jitter_only_in_control(self):
        final = " ".join(probe.WORDS).capitalize() + "?"
        paced, a = self.replay("paced", final)
        jitter, b = self.replay("jitter", final)
        self.assertTrue(a["exact"] and b["exact"])
        self.assertEqual(paced[29:56], list(range(580, 1120, 20)))
        self.assertEqual(jitter[29:56], [1060] + [1100] * 26)
        self.assertEqual(paced[:29] + paced[56:], jitter[:29] + jitter[56:])

    def test_substitution_or_extra_words_fail_without_echoing_text(self):
        original = " ".join(probe.WORDS)
        for changed in (original.replace("weather", "unexpected"), original + " unexpected"):
            _, report = self.replay("paced", changed)
            self.assertFalse(report["exact"])
            self.assertNotIn("unexpected", json.dumps(report))

    def test_strict_pending_cutoff_and_wire_alignment(self):
        common = dict.fromkeys(probe.asr_timing.TIMES + probe.asr_timing.COUNTS, 0)
        common.update(socket=1, segment=1, sent=1)
        first = dict(common, samples=14400, eligible_samples=14400, new_samples=14400,
                     pending_samples=12000, pending_ms=500, partial=1, **{"pass": 1})
        last = dict(common, samples=26401, eligible_samples=26401, new_samples=12001,
                    done=1, **{"pass": 2})
        path = MagicMock()
        path.stat.return_value.st_size = 1000

        def read(delivered):
            path.read_bytes.return_value = (json.dumps(first) + "\n" + json.dumps(last) + "\n").encode()
            return probe.trace(path, 1, 26401, delivered)

        visible = [(14400, True)]
        self.assertEqual(len(read(visible)), 2)
        with self.assertRaises(ValueError):
            read([])
        first["pending_samples"] += 1  # pending_ms still rounds down to 500.
        with self.assertRaises(ValueError):
            read(visible)
        first.update(stale=1, sent=0, partial=0)
        self.assertEqual(len(read([])), 2)
        with self.assertRaises(ValueError):
            read(visible)


if __name__ == "__main__":
    unittest.main()
