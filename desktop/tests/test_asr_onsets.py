"""Pure scorer regressions. Run python3 tests/test_asr_onsets.py without a model."""
import unittest

from asr_onsets import HORIZON_MS, separation


def example(stop):
    trials = [dict(extra_ms=ms, stop=stop, action=False, preview=False,
                   cue="mind" if stop else "move", snapshot_sha256=str(stop))
              for ms in range(0, HORIZON_MS + 1, 20)]
    return dict(voice="test", lead_ms=300, eligible_ms=360, variants={136: trials})


class SeparationTest(unittest.TestCase):
    def setUp(self):
        self.n, self.p = example(False), example(True)
        self.negative = self.n["variants"][136]
        self.positive = self.p["variants"][136]

    def result(self):
        return separation(self.n, self.p, 136)

    def test_requires_stable_suffix_in_both_directions(self):
        self.negative[0].update(stop=True, cue="mind")
        self.negative[2]["cue"] = "other"
        self.positive[4]["stop"] = False
        self.negative[6]["preview"] = True
        row = self.result()
        self.assertTrue(row["false_stop_at_zero"] and row["genuine_stop_at_zero"])
        self.assertEqual(row["stable_extra_ms"], 140)
        self.assertEqual(row["stable_clip_ms"], 500)
        self.assertEqual(row["first_genuine_stop_extra_ms"], 0)

    def test_identical_pcm_cannot_support_a_distinction(self):
        for window in self.positive:
            window["snapshot_sha256"] = self.negative[0]["snapshot_sha256"]
        row = self.result()
        self.assertIsNone(row["first_distinct_pcm_extra_ms"])
        self.assertEqual(row["reason"], "never_separated")

    def test_last_two_snapshots_alone_are_inconclusive(self):
        self.negative[-3]["action"] = True
        self.assertEqual(self.result()["reason"], "transient_or_too_late")
        self.negative[-3]["action"] = False
        self.negative[-4]["stop"] = True
        self.assertEqual(self.result()["stable_extra_ms"], HORIZON_MS - 40)

    def test_misaligned_censored_and_missing_windows(self):
        self.p["eligible_ms"] = 380
        self.assertEqual(self.result()["reason"], "different_vad_offsets")
        self.p["eligible_ms"] = 360
        self.positive.pop()
        self.assertEqual(self.result()["reason"], "endpoint_before_horizon")
        self.negative.clear()
        self.assertEqual(self.result()["reason"], "no_initial_partial")


if __name__ == "__main__":
    unittest.main()
