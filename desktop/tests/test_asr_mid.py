"""Offline checks for the fixed-cut probe. No weights or speech tools needed."""
import unittest
from unittest.mock import patch

import asr_mid as mid


def trajectory(actions, pad=136, phase=0):
    return dict(pad=pad, phase=phase, stop=None, actions=[
        dict(label=label, early=early, at=at) for label, early, at in actions
    ])


def synthetic():
    rows = []
    for n in [30, 40, 50, 60, *range(70, 130), 140, 150]:
        options = []
        for pad in (mid.PADS if 75 <= n <= 120 else [136]):
            loop = pad == 136 and n == 90
            text = "" if loop else "Open the calculator and open private synthetic"
            options.append(dict(text=text, us=502000 if loop else 99000,
                                repeat=3 if loop else 0, calls=2 if loop else 1, pad=pad))
        rows.append(dict(frames=n, final=n == 150, options=options))
    histories = [trajectory([], p, i) for i in range(10) for p in mid.PADS]
    return dict(index=0, bounds=[0, 150], rows=rows, histories=histories)


class MidWindow(unittest.TestCase):
    def test_marker_order(self):
        self.assertTrue(mid.markers("Calculator, AND then")["conjunction"])
        self.assertFalse(mid.markers("and calculator")["conjunction"])
        self.assertFalse(mid.markers("Calculator andrew")["conjunction"])
        self.assertTrue(mid.markers("Never move")["negation"])
        self.assertTrue(mid.markers("actually maximize")["correction"])

    def test_new_earliness_only_accepted_for_matching_launch_in_action_case(self):
        expected = ["open_app.notes"]
        final = trajectory([("open_app.notes", False, 3000)])
        early = trajectory([("open_app.notes", True, 1800)])
        change = mid.decisions(early, final, expected, False)
        self.assertTrue(change["correct"] and change["risky"] and change["earlier"])
        self.assertFalse(mid.decisions(early, final, expected, True)["risky"])
        later = trajectory([("open_app.notes", True, 2100)])
        self.assertTrue(mid.decisions(early, later, expected, False)["risky"])
        self.assertFalse(mid.decisions(later, early, expected, False)["risky"])
        self.assertTrue(mid.decisions(early, final, [], False)["unexpected"])
        snap = trajectory([("snap_window.notes.left", True, 1800)])
        self.assertTrue(mid.decisions(snap, snap, ["snap_window.notes.left"], True)["risky"])
        duplicate = trajectory([("open_app.notes", True, 1800), ("open_app.notes", False, 3000)])
        self.assertTrue(mid.decisions(duplicate, early, expected, True)["unexpected"])

    def describe(self, result):
        with patch.object(mid, "report") as output:
            summaries = mid.describe("t6", bytes(150 * 960), [], "digest", result)
        self.assertNotIn("private synthetic", str(output.call_args))
        return summaries

    def test_fixed_grid_spikes_and_noisy_policy(self):
        data = synthetic()
        data["histories"][1]["stop"] = 1900
        data["histories"][2]["actions"] = [dict(at=2000, label="open_app.editor", early=True)]
        baseline, wider, widest = self.describe(data)
        self.assertEqual(baseline["pairs"], 46)
        self.assertEqual(baseline["decode_ms"]["maximum"], 502)
        for field in ("retries", "repeats", "blanks", "spikes"):
            self.assertEqual(baseline[field], 1)
            self.assertEqual(wider[field], 0)
        self.assertEqual(wider["interrupts"], 1)
        self.assertEqual(wider["lost"], 1)
        self.assertEqual(widest["unexpected"], 1)
        self.assertTrue(wider["reject"] and widest["reject"])

    def test_refuse_incomplete_or_unpaired_comparisons(self):
        for mutate in (
            lambda r: r["rows"].pop(20),
            lambda r: r["rows"][20]["options"].pop(),
            lambda r: r["rows"][-1]["options"].append(dict(pad=384)),
            lambda r: r["histories"].pop(),
        ):
            data = synthetic()
            mutate(data)
            with self.assertRaises(ValueError):
                self.describe(data)


if __name__ == "__main__":
    unittest.main()
