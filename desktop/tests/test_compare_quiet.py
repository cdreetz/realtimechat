"""Synthetic comparison and handshake tests. No provider or device access."""
import unittest

from compare_corrections import Invalid, MODELS
from compare_quiet import FILES, compare
from heldout_voice import Check, check_quiet_gate
from test_compare_corrections import fixture


def recording(gate, miss=False):
    records = fixture(int(gate), miss=miss)
    records[0].update(planner=MODELS[0], voice_quiet_gate_ms=100 if gate else 0,
                      **{k: "1" * 64 for k in FILES})
    for r in records[1:-2]:
        is_dialogue = r["kind"] in ("question", "follow")
        starts = [620, 1800] if is_dialogue else [600]
        if is_dialogue:
            r.update(plan_reused=gate, reuse_lead_ms=200 if gate else None)
            if not gate:
                starts.append(2001)
        r.update(planner_starts_ms=starts, planner_attempts=len(starts),
                 speculative_attempts=2 if is_dialogue else 1,
                 partials=[[300, "Starting"]], requests=[])
        for i, label in enumerate(r["actions"]):
            r["requests"].append(dict(id=r["turn"] * 10 + i, early=False, label=label, status="done",
                                      before_revision=False, at_ms=2002 + i, terminal_ms=2003 + i))
    records[-2].update(counts=dict(completed_actions=3, cancelled_actions=0),
                       planner=dict(eligible=6, attempts=12 if gate else 18,
                                    reused=6 if gate else 0, discarded=6 if gate else 12))
    return records


class QuietTests(unittest.TestCase):
    def test_candidate_needs_positive_confirmation_before_audio(self):
        check_quiet_gate({}, False)
        check_quiet_gate({"voice_quiet_gate_ms": 100}, True)
        for value in (None, True, 0, 99, 100.0):
            with self.assertRaises(Check):
                check_quiet_gate({"voice_quiet_gate_ms": value}, True)
        with self.assertRaises(Check):
            check_quiet_gate({}, True)
        with self.assertRaises(Check):
            check_quiet_gate({"voice_quiet_gate_ms": 100}, False)

    def test_reverse_order_actual_reuse_and_strict_misses(self):
        result = compare(recording(True, miss=True), recording(False))
        self.assertTrue(result["comparable"])
        self.assertEqual(result["order"], "BA")
        self.assertEqual(result["baseline"]["dialogue"]["reused"], 0)
        self.assertEqual(result["gated"]["dialogue"]["reused_turns"], [1, 2, 4, 5, 9, 10])
        self.assertEqual(result["gated"]["dialogue"]["discarded"], 6)
        self.assertEqual(result["gated"]["all_scored_starts"], 18)
        self.assertEqual(result["changed_grades"], [10])
        self.assertEqual(result["same_final"]["delta_ms"]["final_to_pcm_ms"]["median"], 1)
        self.assertEqual(result["same_final"]["gated"]["final_to_token_ms"]["n"], 6)
        self.assertTrue(result["same_ordered_actions"])

    def test_transcript_changes_are_distinct_from_partial_changes(self):
        candidate = recording(True)
        candidate[1]["heard"][0] += "."
        candidate[3]["partials"] = [[301, "One"], [321, "Two"]]
        candidate[6]["heard"][0] += "!"
        results = compare(recording(False), candidate)
        self.assertEqual(results["changed_finals"], [1, 6])
        self.assertEqual(results["changed_partial_sequences"], [3])
        self.assertEqual(results["same_final"]["turns"], [2, 4, 5, 9, 10])
        self.assertEqual(results["all_dialogue"]["baseline"]["attempts"], 18)
        self.assertEqual(results["same_final"]["baseline"]["attempts"], 15)

    def test_no_deltas_for_false_stop_or_truncated_session(self):
        rows = recording(True)
        failure = dict(failed_turn=11, completed=10, unscored=2, prior_misses=[], kind="negative",
                       pcm_sha256=rows[11]["pcm_sha256"], mic_failure="partial_false_stop", requests=[])
        for tail in ([], [failure, dict(status="failed", remote=True, voice="espeak")]):
            result = compare(recording(False), rows[:11] + tail)
            self.assertFalse(result["comparable"])
            self.assertNotIn("same_final", result)
            self.assertNotIn("all_dialogue", result)
            self.assertIsNone(result["same_ordered_actions"])
            self.assertEqual(result["gated"]["unscored"], [11, 12])
            if tail:
                self.assertTrue(result["gated"]["false_stop"])

    def test_reject_mislabelled_attempts_artifacts_and_interventions(self):
        for index, field, value in [
            (0, "voice_quiet_gate_ms", 0), (0, "planner", MODELS[1]), (0, "gateway_sha256", "2" * 64),
            (0, "asr_sha256", "3" * 64), (0, "helper_sha256", "4" * 64), (1, "pcm_sha256", "b" * 64),
            (1, "plan_reused", False), (1, "speculative_attempts", 3), (1, "reuse_lead_ms", 201),
            (1, "planner_starts_ms", [500, 2001]), (1, "planner_attempts", 3),
            (12, "requests", []), (-2, "planner", dict(eligible=0))]:
            with self.subTest(field=field), self.assertRaises(Invalid):
                rows = recording(True)
                rows[index][field] = value
                compare(recording(False), rows)

    def test_completed_preview_cannot_hide_cancelled_action(self):
        rows = recording(True)
        row = rows[12]
        wrong = "snap_window.notes.right"
        row["requests"].insert(0, dict(id=98, label=wrong, before_revision=True, early=True,
                                       status="cancelled", at_ms=1200, terminal_ms=1500))
        row["actions"].insert(0, wrong)
        row.update(hit=False, strict_hit=False, cancelled_actions=[wrong])
        rows[-2].update(failed_turns=[12], strict_failed_turns=[12])
        rows[-2]["scores"]["revision"] = [1, 2]
        rows[-2]["strict_scores"]["revision"] = [1, 2]
        rows[-2]["counts"]["cancelled_actions"] = 1
        rows[-1]["status"] = "failed"
        result = compare(recording(False), rows)
        self.assertFalse(result["same_ordered_actions"])
        self.assertEqual(result["gated"]["action_misses"], [12])
        self.assertTrue(result["gated"]["actions"][-1]["premature_layout"])


if __name__ == "__main__":
    unittest.main()
