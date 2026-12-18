"""Synthetic comparison and handshake tests. No provider or device access."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from compare_corrections import HELD_DIGEST, HELDOUT, Invalid, MODELS
from compare_quiet import FILES, compare
from heldout_voice import Check, check_quiet_gate
import hosted_voice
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


def wide(gate):
    header = recording(gate)[0]
    hashes = [f"{n:064x}" for n in range(1, 22)]
    header.update(profile="heldout", fixtures=21, voice="piper", pcm_sha256=HELD_DIGEST["piper"],
                  per_turn_sha256=hashes)
    rows = []
    for n, case in enumerate(HELDOUT, 1):
        restart = case.kind == "restart"
        text = case.text.replace("|", " ")
        actions = list(case.actions)
        row = dict(turn=n, kind=case.kind, reference=text, pcm_sha256=hashes[n - 1],
                   expected=actions, actions=actions.copy(), completed_actions=actions.copy(),
                   cancelled_actions=[], hit=True, heard=[] if restart else [text], partials=[[500, "First"]],
                   final_ms=None if restart else 2000, stop_to_clear_ms=.3 if restart else None,
                   final_to_token_ms=None if restart else 10, final_to_pcm_ms=None if restart else 150,
                   requests=[], planner_attempts=0, speculative_attempts=0, planner_starts_ms=[])
        if case.target:
            starts = [500, 1700] if gate else [500, 1700, 2001]
            row.update(expected_answer=case.target, answer_hit=True, answer_labels=[case.target],
                       answer_negated=False, plan_reused=gate, reuse_lead_ms=300 if gate else None,
                       planner_attempts=len(starts), planner_starts_ms=starts, speculative_attempts=2)
            if case.kind == "follow":
                row.update(previous_hit=True)
        for i, label in enumerate(actions):
            early = label.startswith("open_app.")
            row["requests"].append(dict(id=10 * n + i, label=label, status="done", early=early,
                                        before_revision=early, at_ms=1000 if early else 2010,
                                        terminal_ms=1001 if early else 2011))
        rows.append(row)
    scores = dict(question=[6, 6], follow=[6, 6], restart=[2, 2], negative=[2, 2], revision=[5, 5])
    summary = dict(summary=True, turns=21, scores=scores, failed_turns=[], remote=True,
                   counts=dict(completed_actions=7, cancelled_actions=0),
                   planner=dict(eligible=12, attempts=24 if gate else 36,
                                reused=12 if gate else 0, discarded=12 if gate else 24),
                   final_to_token_ms=dict(n=12, median=10, p95=10, max=10),
                   final_to_pcm_ms=dict(n=12, median=150, p95=150, max=150))
    return [header, *rows, summary, dict(status="passed", remote=True, voice="piper")]


class HeldoutTests(unittest.TestCase):
    def test_original_grades_and_twenty_one_ordered_fixtures(self):
        candidate = wide(True)
        candidate[1].update(answer_labels=["sunday"], answer_hit=False, hit=False)
        candidate[2].update(previous_hit=False, hit=False)
        candidate[7]["heard"] = ["What country was that?"]
        candidate[-2]["failed_turns"] = [1, 2]
        candidate[-2]["scores"].update(question=[5, 6], follow=[5, 6])
        candidate[-1]["status"] = "failed"
        result = compare(wide(False), candidate)
        self.assertEqual(result["profile"], "heldout")
        self.assertEqual(result["gated"]["hits"], 19)
        self.assertEqual(result["changed_grades"], [1, 2])
        self.assertEqual(result["changed_finals"], [7])
        self.assertEqual(result["same_final"]["gated"]["reused"], 11)
        self.assertEqual(result["all_dialogue"]["baseline"]["attempts"], 36)
        self.assertEqual(result["gated"]["final_to_pcm_ms"]["n"], 12)
        self.assertEqual(len(result["gated"]["actions"]), 5)
        self.assertTrue(result["same_ordered_actions"])
        timing = result["timing_by_turn"]
        self.assertEqual({k: len(v) for k, v in timing.items()}, dict(dialogue=12, negative=2, revision=5))
        self.assertFalse(timing["dialogue"][1]["gated"]["hit"])
        self.assertFalse(next(t for t in timing["dialogue"] if t["turn"] == 7)["same_final"])

    def test_command_breakdown_separates_post_token_delay_and_preserves_nulls(self):
        base, gated = wide(False), wide(True)
        base[17].update(final_to_token_ms=.11, final_to_pcm_ms=265.82)
        gated[17].update(final_to_token_ms=.17, final_to_pcm_ms=372.91)
        gated[15].update(final_to_pcm_ms=None)
        result = compare(base, gated)
        self.assertEqual(result["all_dialogue"]["delta_ms"]["final_to_pcm_ms"]["median"], 0)
        row = result["timing_by_turn"]["revision"][0]
        self.assertEqual(row["turn"], 17)
        self.assertIsNone(row["baseline"]["plan_reused"])
        self.assertEqual(row["baseline"]["token_to_pcm_ms"], 265.71)
        self.assertEqual(row["delta_ms"], dict(last_start_minus_final_ms=None, final_to_token_ms=.06,
                                               token_to_pcm_ms=107.03, final_to_pcm_ms=107.09))
        negative = result["timing_by_turn"]["negative"][0]
        self.assertIsNone(negative["delta_ms"]["token_to_pcm_ms"])
        self.assertIsNone(negative["delta_ms"]["final_to_pcm_ms"])
        gated[17]["final_to_pcm_ms"] = .13
        with self.assertRaises(Invalid):
            compare(base, gated)

    def test_incomplete_wide_run_cannot_hide_different_unsent_audio(self):
        candidate = wide(True)
        failure = dict(failed_turn=8, completed=7, unscored=14, prior_misses=[], kind="question",
                       pcm_sha256=candidate[8]["pcm_sha256"], mic_failure=None, requests=[])
        partial = [*candidate[:8], failure, dict(status="failed", voice="piper", remote=True)]
        result = compare(wide(False), partial)
        self.assertFalse(result["comparable"])
        self.assertEqual(result["gated"]["aborted_turn"], 8)
        self.assertEqual(result["gated"]["unscored"], list(range(8, 22)))
        self.assertEqual(result["gated"]["scored_only"]["follow"], [3, 3])
        self.assertNotIn("same_final", result)
        partial[0]["per_turn_sha256"][-1] = "c" * 64
        with self.assertRaises(Invalid):
            compare(wide(False), partial)

    def test_reject_wrong_voice_digest_mixed_profiles_and_inconsistent_hits(self):
        for index, field, value in [(0, "pcm_sha256", HELD_DIGEST["espeak"]), (6, "answer_negated", True),
                                    (7, "previous_hit", False), (21, "completed_actions", [])]:
            with self.subTest(field=field), self.assertRaises(Invalid):
                changed = wide(True)
                changed[index][field] = value
                compare(wide(False), changed)
        with self.assertRaises(Invalid):
            compare(wide(False), recording(True))

    def test_reject_changed_synthesis_before_starting_helper(self):
        args = SimpleNamespace(voice="piper", binary="unused", voice_quiet_gate=True)
        with patch.object(hosted_voice.held, "check_holdout"), \
                patch.object(hosted_voice.held, "piper_audio"), \
                patch.object(hosted_voice.held, "synthesize", return_value=([bytes(960)], None)) as synth, \
                patch.object(hosted_voice.held, "run") as driver:
            with self.assertRaises(Check):
                hosted_voice.heldout(args)
            self.assertEqual([c.args[0] for c in synth.call_args_list], list(HELDOUT))
            driver.assert_not_called()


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
        timing = result["timing_by_turn"]
        self.assertEqual({k: len(v) for k, v in timing.items()}, dict(dialogue=6, negative=2, revision=2))
        row = timing["dialogue"][-1]
        self.assertEqual(row["turn"], 10)
        self.assertFalse(row["gated"]["hit"])
        self.assertFalse(row["baseline"]["plan_reused"])
        self.assertTrue(row["gated"]["plan_reused"])
        self.assertEqual(row["baseline"]["last_start_minus_final_ms"], 1)
        self.assertEqual(row["gated"]["last_start_minus_final_ms"], -200)
        self.assertEqual(row["delta_ms"], dict(last_start_minus_final_ms=-201, final_to_token_ms=1,
                                               token_to_pcm_ms=0, final_to_pcm_ms=1))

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
            self.assertNotIn("timing_by_turn", result)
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
