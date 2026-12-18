"""Offline first-burst scoring checks. No helper, decoder or network."""
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest

import asr_fresh as probe
from continuous_voice import Check, FRAME


def effects(stop=False, preview=None, executed=False, cancelled=False):
    return dict(stop=stop, preview=preview or [], executed=executed, cancelled=cancelled)


def clip(early="Stop!", shipped="Stop.", kind="stop", us=70_000, buffered=False):
    from score_voice import stop

    pcm = b"".join(bytes([n]) * FRAME for n in range(60))
    lead, start, preroll = (300, 6, 15) if buffered else (0, 0, 5)
    raw = bytes(lead * 48) + pcm + bytes(40 * FRAME)
    reference = "Stop." if kind == "stop" else "Never move this."
    case = dict(voice="synthetic", case="clip", lead_ms=lead, kind=kind, reference=reference,
                pcm_sha256=sha256(pcm).hexdigest(), raw=raw, derived=False)
    base = dict(**effects(stop(shipped)), text=shipped, us=80_000, end=start + 30)
    packet = dict(bounds=[start, start + 30], preroll=preroll, shipped=base,
                  early=None, sequence=None, early_first=not buffered)
    if not buffered:
        packet["early"] = dict(**effects(stop(early)), text=early, us=us, end=start + 24)
        packet["sequence"] = dict(possible_plan=False, second=None if stop(early) else effects(stop(shipped)))
    old = dict(**case, snapshot_sha256=sha256(raw[start * FRAME:(start + 30) * FRAME]).hexdigest(),
               eligible_ms=(start + 30) * 20 - lead, variants={"136": effects(stop(shipped))})
    return case, packet, SimpleNamespace(reference={probe.alignment.key(case): old})


def score(*sample):
    return probe.summary("synthetic", [probe.describe(*sample)])


class FreshTests(unittest.TestCase):
    def test_production_recognition_and_cadence_unchanged(self):
        native, runner = probe.sources()
        root = probe.finals.ROOT / "crates/local-asr/src"
        self.assertEqual(native, (root / "native.rs").read_text())
        self.assertTrue(runner.startswith((root / "lib.rs").read_text()))
        self.assertIn("let fresh = preroll < 15;", runner)
        self.assertIn("segment.due(false)", runner)
        self.assertIn("a, a + 24", runner)
        self.assertIn("Effect::Interrupted", runner)

    def test_pcm_boundaries_and_early_stop_do_not_use_later_speech(self):
        case, packet, args = clip()
        row = probe.describe(case, packet, args)
        for arm, frames in (("early", 24), ("shipped", 30)):
            self.assertEqual(row[arm]["snapshot_sha256"], sha256(case["raw"][:frames * FRAME]).hexdigest())
        self.assertEqual(row["candidate_stop_ms"], 550)
        self.assertIsNone(row["second_arrival_ms"])
        self.assertEqual(row["stop_lead_ms"], 130)
        self.assertFalse(score(case, packet, args)["reject"])
        packet["sequence"]["second"] = effects()
        with self.assertRaises(Check):
            probe.describe(case, packet, args)

    def test_buffered_control_is_observed_without_an_earlier_arm(self):
        case, packet, args = clip(buffered=True)
        row = probe.describe(case, packet, args)
        self.assertFalse(row["eligible"])
        self.assertEqual(row["shipped"]["capture_ms"], 420)
        self.assertEqual(row["candidate_stop_ms"], 500)
        self.assertEqual(score(case, packet, args)["unmodified"], 1)
        packet["early"] = clip()[1]["early"]
        with self.assertRaises(Check):
            probe.describe(case, packet, args)

    def test_wrong_first_stop_cannot_be_corrected_by_the_baseline(self):
        case, packet, args = clip("Never mind.", "Never move", kind="negative")
        row = probe.describe(case, packet, args)
        result = probe.summary("synthetic", [row, probe.describe(*clip())])
        self.assertEqual(result["new_false_stops"], ["clip@0"])
        self.assertEqual(result["combined_false_stops"], ["clip@0"])
        self.assertEqual(result["shipped_false_stops"], [])
        self.assertTrue(result["reject"])

    def test_overrun_is_charged_to_fallback_and_first_hit_loss_stays_visible(self):
        sample = clip("Step", us=142_500)
        row = probe.describe(*sample)
        self.assertEqual(row["candidate_stop_ms"], 702.5)
        self.assertEqual(row["baseline_slip_ms"], 22.5)
        result = score(*sample)
        self.assertEqual(result["early_hits"], 0)
        self.assertEqual(result["combined_hits"], 1)
        self.assertEqual(result["lost_first_hits"], ["clip@0"])
        self.assertEqual(result["lost_stops"], [])
        self.assertEqual(result["over_budget"], ["clip@0"])
        self.assertEqual(result["delayed_stops"], ["clip@0"])
        self.assertEqual(result["matched_stop_lead_ms"]["median"], -22.5)
        self.assertTrue(result["reject"])
        self.assertEqual(score(*clip("", us=120_000))["over_budget"], [])

    def test_second_update_can_expose_planning_and_early_action_side_effects(self):
        case, packet, args = clip("Step back")
        packet["early"]["preview"] = ["unwanted"]
        packet["sequence"].update(possible_plan=True, second=effects(stop=True, executed=True, cancelled=True))
        result = score(case, packet, args)
        for flag in ("possible_plans", "possible_cancelled_plans", "executions", "changed_previews"):
            self.assertEqual(result[flag], ["clip@0"])
        self.assertTrue(result["reject"])

    def test_only_exact_source_and_causal_snapshots_are_accepted(self):
        case, packet, args = clip()
        for changes in (dict(preroll=2), dict(preroll=15), dict(bounds=[0, 31]), dict(early=None)):
            with self.assertRaises(Check):
                probe.describe(case, dict(packet, **changes), args)
        for field, value in (("end", 25), ("us", 0), ("stop", False), ("executed", 1)):
            wrong = deepcopy(packet)
            wrong["early"][field] = value
            with self.assertRaises(Check):
                probe.describe(case, wrong, args)
        with self.assertRaises(Check):
            probe.describe(dict(case, pcm_sha256="bad"), packet, args)
        with self.assertRaises(Check):
            probe.describe(dict(case, raw=bytes(len(case["raw"]))), packet, args)


if __name__ == "__main__":
    unittest.main()
