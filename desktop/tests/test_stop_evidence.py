"""Pinned archive regression and small adversarial Stop comparisons."""
import unittest

import stop_evidence as audit


FALSE = {"piper/t11@295", "piper/t11@300", "piper/control7@300"}
MATCHES = {"piper/control3@295", "piper/control3@300"}


class Archives(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, cls.meta = audit.load()
        cls.report = audit.summarize(cls.cases)

    def test_repeated_windows_do_not_inflate_recordings_or_count_as_fresh(self):
        full, paired = self.report["full"], self.report["paired"]
        self.assertEqual((full["windows"], paired["windows"], full["recordings"]), (84, 66, 30))
        for group in full, paired:
            self.assertEqual((group["hits"], group["genuine"]), (18, 40))
            self.assertEqual(set(group["false_stops"]), FALSE)
        self.assertEqual(len({self.cases[k]["pcm_sha256"] for k in FALSE}), 2)
        self.assertTrue(all(self.cases[k]["preroll_ms"] == 300 for k in FALSE))
        self.assertEqual(self.meta["paced_t11_stop_ms"], 424.09)

    def test_text_and_preroll_collide_on_piper_pcm_itself_collides_on_espeak(self):
        matches = self.report["same_trigger"]
        self.assertTrue(any(set(g["others"]) == FALSE and MATCHES <= set(g["genuine"])
                            for g in matches))
        for lead in audit.BUFFERED:
            self.assertTrue(any(f"espeak/t11@{lead}" in g["others"]
                                and f"espeak/control3@{lead}" in g["genuine"]
                                for g in self.report["identical_pcm"]))
        self.assertFalse(any(set(g["others"]) & FALSE for g in self.report["identical_pcm"]))

    def test_earlier_alternatives_do_not_separate_all_cases(self):
        arms = self.report["decoder_arms"]
        self.assertEqual(len(arms), 13)
        self.assertFalse(any(a["separates_all"] for a in arms.values()))
        t = arms["no_timestamps"]
        self.assertEqual((len(t["lost"]), len(t["gained"])), (5, 3))
        self.assertTrue(MATCHES <= set(t["lost"]))
        self.assertEqual(set(t["inconclusive"]), FALSE)
        self.assertEqual(t["recovered"], [])

    def test_future_utterance_does_not_erase_paced_stop(self):
        self.assertEqual(self.report["later_windows"], 12)
        self.assertIn(20, self.report["later_false_to_move_extra_ms"]["piper/t11@300"])
        self.assertIn(20, self.report["later_genuine_misses_extra_ms"]["piper/control3@300"])
        self.assertEqual(self.report["false_without_sweep"], ["piper/control7@300"])


class Guards(unittest.TestCase):
    def test_require_complete_exact_grid(self):
        r = dict(voice="piper", case="t11", kind="negative", lead_ms=300)
        end = dict(status="completed")
        expected = {("piper", "t11", 300)}
        for rows in ([r], [end], [r, r, end], [dict(r, kind="stop"), end], [dict(r, lead_ms=0), end]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                audit.indexed(rows, expected)

    def test_deadline_and_both_hashes_must_match(self):
        fresh = dict(pcm_sha256="source", shipped=dict(capture_ms=360, snapshot_sha256="window"))
        original = dict(pcm_sha256="source", snapshot_sha256="window", eligible_ms=360)
        audit.same_window(fresh, original)
        for key, value in (("snapshot_sha256", "other"), ("pcm_sha256", "other"), ("eligible_ms", 365)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.same_window(fresh, dict(original, **{key: value}))

    def test_blank_wrong_prefix_or_execution_never_resolves_a_negative(self):
        def variant(text, preview=None, executed=False):
            return audit.observation(dict(text=text, stop=audit.stop(text), preview=preview or [],
                                          executed=executed), "Never move this.")
        base = variant("Never mind.")
        for candidate in (variant(""), variant("Never"), variant("Never make"),
                          variant("Never move", ["preview"]), variant("Never move", executed=True)):
            trials = dict(n=dict(positive=False, baseline=base, variants=dict(alt=candidate)))
            self.assertEqual(audit.compare(trials, "alt")["inconclusive"], ["n"])
        with self.assertRaises(ValueError):
            audit.observation(dict(text="Stop.", stop=False, executed=False, preview=[]), "Stop.")

    def test_gains_never_offset_a_lost_genuine_hit(self):
        stop = dict(stop=True, executed=False, preview=[], prefix_words=0)
        other = dict(stop=False, executed=False, preview=[], prefix_words=2)
        trials = dict(neg=dict(positive=False, baseline=stop, variants=dict(alt=other)),
                      lost=dict(positive=True, baseline=stop, variants=dict(alt=other)),
                      gained=dict(positive=True, baseline=other, variants=dict(alt=stop)))
        report = audit.compare(trials, "alt")
        self.assertEqual(report["lost"], ["lost"])
        self.assertEqual(report["gained"], ["gained"])
        self.assertEqual(report["recovered"], ["neg"])
        self.assertFalse(report["separates_all"])


if __name__ == "__main__":
    unittest.main()
