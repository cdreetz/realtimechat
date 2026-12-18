"""Offline checks for the synthetic action probe pairing."""
import json
import unittest

from asr_timing import COUNTS, TIMES, Invalid, compare


def decode(n, samples, previous, partial, arrival, end, **flags):
    row = dict.fromkeys(COUNTS + TIMES, 0)
    row.update(socket=1, segment=1, partial=partial, samples=samples, eligible_samples=samples,
               new_samples=samples - previous, first_pcm_ms=40, last_pcm_ms=arrival,
               end_ms=end, sent=1, **{"pass": n})
    row.update(flags)
    return row


class Pairing(unittest.TestCase):
    def setUp(self):
        self.rows = [
            decode(1, 14400, 0, 1, 600, 690),
            decode(2, 19200, 14400, 0, 800, 998, blank=1, decode_ms=198),
            decode(3, 26400, 19200, 2, 1110, 1230, eligible_samples=24000,
                   lock_samples=2400, queue_ms=115, lock_ms=110),
            decode(4, 26400, 26400, 0, 1110, 1460, done=1),
        ]
        self.client = dict(actions=3, partial_ms=[780, 1360], partials=2, final_ms=1600,
                           first_partial_ms=780, first_calculator_ms=780, first_calculator_partial=1,
                           first_calculator_and_ms=1360, first_calculator_and_partial=2)

    def test_blank_is_excluded_from_ordinals_but_included_in_interval(self):
        client = dict(self.client, untrusted_field="private")
        result, = compare(self.rows, [client])
        self.assertNotIn("private", json.dumps(result))
        gap = result["target_to_conjunction"]
        self.assertEqual(gap["passes"], 2)
        self.assertEqual(gap["blanks"], 1)
        self.assertEqual(gap["max_decode_ms"], 198)
        self.assertEqual(gap["lock_audio_ms"], 100)
        self.assertEqual(gap["max_step_ms"], 300)
        self.assertEqual([gap[k] for k in ("elapsed_ms", "audio_ms", "ingress_drift_ms",
                                            "gateway_delta_ms", "return_drift_ms")],
                         [580, 500, 10, 30, 40])

    def test_same_partial_or_missing_marker(self):
        self.client.update(first_calculator_partial=2, first_calculator_ms=1360)
        result, = compare(self.rows, [self.client])
        self.assertEqual(result["target_to_conjunction"]["elapsed_ms"], 0)
        self.client.update(first_calculator_and_partial=None, first_calculator_and_ms=None)
        result, = compare(self.rows, [self.client])
        self.assertIsNone(result["target_to_conjunction"])

    def test_refuse_missing_shifted_interleaved_or_unmatched_data(self):
        for rows in [self.rows[:-1], self.rows[:1] + self.rows[2:],
                     self.rows + self.rows, [dict(self.rows[0], socket=2)] + self.rows[1:]]:
            with self.assertRaises(Invalid):
                compare(rows, [self.client])
        with self.assertRaisesRegex(Invalid, "partial count mismatch"):
            compare(self.rows, [dict(self.client, partial_ms=[780], partials=1)])
        with self.assertRaisesRegex(Invalid, "marker"):
            compare(self.rows, [dict(self.client, first_calculator_and_partial=1)])

    def test_unpaired_rows_preserve_counts_but_never_propose_an_alignment(self):
        client = dict(self.client, partial_ms=[780], partials=1,
                      first_calculator_and_partial=None, first_calculator_and_ms=None)
        result, = compare(self.rows, [client], report_unpaired=True)
        self.assertEqual(result, dict(trial=1, status="unpaired",
                                      server_partials=2, client_partials=1))
        with self.assertRaises(Invalid):
            compare(self.rows[:-1], [client], report_unpaired=True)
        with self.assertRaisesRegex(Invalid, "count mismatch"):
            compare(self.rows, [dict(self.client, partial_ms=[780, 1360, 1450], partials=3)],
                    report_unpaired=True)


if __name__ == "__main__":
    unittest.main()
