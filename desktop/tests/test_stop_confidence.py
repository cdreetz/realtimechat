"""No model, subprocess or microphone required."""
from hashlib import sha256
import json
from types import SimpleNamespace
import unittest

from continuous_voice import Check, FRAME
import stop_confidence as probe


def measure(**changes):
    row = dict(passes=1, lexical_tokens=2, min_p=0.65, last_p=0.78,
               first_equals_output=True, repeated_stop=False)
    row.update(changes)
    return row


def example():
    raw = bytes(FRAME * 31)
    digest = sha256(raw).hexdigest()
    case = dict(raw=raw, voice="piper", case="t11", kind="negative", pcm_sha256=digest,
                reference="Never move this.", lead_ms=300)
    prediction = dict(text="Never mind.", stop=True, preview=[], executed=False)
    old = dict(**case, input_sha256=digest, vad_start_frame=0,
               shipped=dict(**prediction, end=30, capture_ms=300,
                            snapshot_sha256=sha256(raw[:30 * FRAME]).hexdigest()))
    trial = dict(**prediction, confidence=measure(), pad=136, us=85_000)
    return case, dict(bounds=[0, 30], rows=[trial]), SimpleNamespace(reference={probe.alignment.key(case): old})


class ConfidenceTests(unittest.TestCase):
    def test_only_readback_changes_the_decoder_and_reuses_onset(self):
        decoder, driver = probe.sources()
        source = (probe.finals.ROOT / "crates/local-asr/src/native.rs").read_text()
        self.assertEqual(decoder.replace(probe.SET_EOT, "").replace(probe.CAPTURE, ""), source)
        self.assertLess(decoder.index(".full(params, mono)"), decoder.index(probe.CAPTURE))
        self.assertEqual(driver.count("fn first("), 1)
        self.assertIn("if segment.due(false)", driver)
        self.assertIn("Effect::Interrupted", driver)
        self.assertIn("token.token_probability()", driver)
        self.assertIn("0..eot", driver)
        self.assertLess(driver.index('take_confidence("")'), driver.index("while !cursor.is_empty()"))

    def test_exact_snapshot_only_no_raw_hypotheses(self):
        case, result, args = example()
        outcome = probe.describe(case, result, args)
        self.assertTrue(outcome["available"] and outcome["triggered"])
        self.assertFalse(outcome["positive"])
        self.assertNotIn("Never", json.dumps(outcome))
        for bounds in ([1, 31], [0, 29]):
            with self.assertRaises(Check):
                probe.describe(case, dict(result, bounds=bounds), args)
        with self.assertRaises(Check):
            probe.describe(dict(case, raw=b"a" + case["raw"][1:]), result, args)
        for key, value in (("text", "Nevermind."), ("stop", False), ("executed", True),
                           ("preview", ["a"]), ("extra_ms", 0), ("pad", 384)):
            with self.subTest(field=key), self.assertRaises(Check):
                probe.describe(case, dict(result, rows=[dict(result["rows"][0], **{key: value})]), args)

    def test_probability_guard_and_repeated_or_multiple_decodes(self):
        for bad in (dict(last_p=float("nan")), dict(last_p=float("inf")), dict(last_p=True),
                    dict(last_p=1.01), dict(min_p=-0.1), dict(min_p=0.99), dict(passes=0),
                    dict(lexical_tokens=0), dict(lexical_tokens=False), dict(last_p=None)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                probe.confidence(measure(**bad))
        for excluded in (dict(first_equals_output=False), dict(repeated_stop=True), dict(passes=2),
                         dict(lexical_tokens=0, min_p=None, last_p=None)):
            self.assertFalse(probe.confidence(measure(**excluded)))

    def test_tie_or_one_missed_genuine_hit_prevents_gap(self):
        rows = [
            dict(id="g", positive=True, triggered=True, available=True, min_p=0.1, last_p=0.7),
            dict(id="f", positive=False, triggered=True, available=True, min_p=0.1, last_p=0.3),
            dict(id="miss", positive=True, triggered=False, available=False),
        ]
        self.assertEqual(probe.ranges(rows, "min_p")["false_at_or_above_lowest_hit"], ["f"])
        self.assertEqual(probe.ranges(rows, "last_p")["status"], "gap_on_sample_only")
        rows.append(dict(id="g2", positive=True, triggered=True, available=True, min_p=0.2, last_p=0.25))
        self.assertEqual(probe.ranges(rows, "last_p")["genuine_at_or_below_highest_false"], ["g2"])
        rows[0]["available"] = False
        self.assertEqual(probe.ranges(rows, "last_p")["status"], "incomplete")
        with self.assertRaises(ValueError):
            probe.summary(rows)


if __name__ == "__main__":
    unittest.main()
