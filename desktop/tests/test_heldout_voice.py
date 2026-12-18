"""Offline lifecycle and scoring checks. No models, audio devices or sockets."""
import json
import unittest
from unittest.mock import patch

import corrected_voice
import heldout_voice as held


RIGHT = dict(kind="snap_window", app="editor", layout="right")
LEFT = dict(RIGHT, layout="left")
PREVIEW = "Preview only. No desktop changes."
NUMBER, CASE = next((n, case) for n, case in enumerate(held.CASES, 1)
                    if case.actions == ("snap_window.editor.right",))


class HeldoutVoiceTests(unittest.TestCase):
    def probe(self, remote=False):
        # The text and audio readiness gates are already satisfied. Deliver
        # transcripts and actual action lifecycle messages in wire order.
        self.p = held.Harness(None, 0, remote=remote)
        self.turn = self.p.active = held.Trial(NUMBER, CASE.kind, 0, started=1, onset=1.05,
                                               token=3, finished=3.1, pcm=3.2, size=9600,
                                               fixture_end=4)
        self.now = 1.2
        self.emit(type="transcript", text=CASE.text.split("|")[0], final=False)

    def emit(self, **event):
        self.now += 0.01
        with patch.object(held, "monotonic", return_value=self.now), \
                patch.object(held.cv, "monotonic", return_value=self.now):
            self.p.update(json.dumps(event))

    def action(self, status, action=RIGHT, ident=1, early=False, detail=None):
        if detail is None:
            detail = PREVIEW if status == "done" else ""
        self.emit(type="action", status=status, id=ident, action=action, early=early, detail=detail)

    def correct(self, text=None, final=True):
        self.turn.correction = self.turn.correction or self.now
        self.emit(type="transcript", text=text or CASE.text.replace("|", " "), final=final)

    def finish(self):
        with patch.object(held, "report") as writer:
            self.p.finish(4.1)
        writer.assert_called_once_with(**self.p.rows[0])
        return self.p.rows[0]

    def test_exact_preview_must_finish_even_on_local_route(self):
        for remote in (False, True):
            with self.subTest(remote=remote):
                self.probe(remote)
                self.correct()
                self.action("running")
                self.assertFalse(self.turn.ready())
                with self.assertRaisesRegex(held.Check, "incomplete response"):
                    self.finish()
                with self.assertRaisesRegex(held.Check, "preview confirmation"):
                    self.action("done", detail="Opened a live window")
                self.action("done")
                row = self.finish()
                self.assertTrue(row["hit"])
                self.assertEqual(row["actions"], row["completed_actions"])
                self.assertEqual(row["cancelled_actions"], [])
                self.assertTrue(row["correction_cue"]["target_after_marker"])
                self.assertTrue(row["requests"][0]["target_after_marker"])

    def test_withdrawal_is_still_a_dispatch_but_never_a_completed_preview(self):
        self.probe(remote=True)
        self.action("running", LEFT, early=True)
        self.correct()
        self.action("cancelled", LEFT, early=True)
        self.action("running", ident=2)
        self.action("done", ident=2)
        row = self.finish()
        self.assertFalse(row["hit"])
        self.assertEqual(row["outcome"], "additional")
        self.assertEqual(row["preview_outcome"], "complete")
        self.assertEqual(row["completed_actions"], ["snap_window.editor.right"])
        self.assertEqual(row["cancelled_actions"], ["snap_window.editor.left"])
        self.assertEqual([r["status"] for r in row["requests"]], ["cancelled", "done"])
        self.assertEqual(self.p.counts["completed_actions"], 1)
        self.assertEqual(self.p.counts["cancelled_actions"], 1)

    def test_cancelled_expected_dispatch_alone_cannot_pass(self):
        self.probe()
        self.correct(final=False)
        self.action("running", early=True)
        self.action("cancelled", early=True)
        self.correct()
        row = self.finish()
        self.assertFalse(row["hit"])
        self.assertEqual(row["outcome"], "complete")
        self.assertEqual(row["preview_outcome"], "miss")

    def test_wrong_completed_preview_cannot_be_erased_by_correction(self):
        self.probe()
        self.action("running", LEFT, early=True)
        self.action("done", LEFT, early=True)
        self.correct()
        self.action("running", ident=2)
        self.action("done", ident=2)
        row = self.finish()
        self.assertFalse(row["hit"])
        self.assertEqual(row["preview_outcome"], "additional")
        self.assertEqual(row["completed_actions"], row["actions"])

    def test_guessed_correct_layout_before_revision_still_fails(self):
        self.probe()
        self.action("running", early=True)
        self.action("done", early=True)
        self.correct()
        row = self.finish()
        self.assertTrue(row["requests"][0]["before_revision"])
        self.assertEqual(row["preview_outcome"], "complete")
        self.assertFalse(row["hit"])

    def test_terminal_events_must_match_dispatch_and_cannot_be_replayed(self):
        for status in ("done", "cancelled"):
            with self.subTest(status=status):
                self.probe()
                self.action("running", early=True)
                for change in (dict(action=LEFT), dict(action=dict(RIGHT, app="browser")),
                               dict(ident=2), dict(early=False), dict(ident=True), dict(early=1)):
                    with self.subTest(change=change), self.assertRaises(held.Check):
                        self.action(status, **{"early": True, **change})
                self.assertEqual(len(self.turn.pending), 1)
                self.action(status, early=True)
                with self.assertRaises(held.Check):
                    self.action("done", early=True)
                with self.assertRaises(held.Check):
                    self.action("running", early=True)

    def test_only_early_dispatch_can_be_withdrawn(self):
        self.probe()
        self.correct()
        with self.assertRaises(held.Check):
            self.action("running", dict(kind="open_app", layout="notes"))
        self.action("running")
        for status in ("cancelled", "approval", "failed"):
            with self.subTest(status=status), self.assertRaises(held.Check):
                self.action(status)

    def test_target_before_marker_is_not_evidence_and_does_not_change_grading(self):
        self.probe()
        self.correct("Move the editor right, actually put it on the left.")
        self.action("running")
        self.action("done")
        row = self.finish()
        self.assertTrue(row["hit"])
        self.assertTrue(row["correction_cue"]["marker_heard"])
        self.assertFalse(row["correction_cue"]["target_after_marker"])
        self.assertFalse(row["requests"][0]["target_after_marker"])
        with patch.object(held, "report") as writer:
            held.summarize(self.p.rows, self.p.counts)
        self.assertEqual(writer.call_args.kwargs["missing_correction_evidence"], [NUMBER])

    def test_final_cue_cannot_retroactively_justify_early_action(self):
        self.probe()
        self.correct("Move the editor left, actually put it", final=False)
        self.action("running", early=True)
        self.action("done", early=True)
        self.correct()
        row = self.finish()
        self.assertTrue(row["correction_cue"]["target_after_marker"])
        self.assertFalse(row["requests"][0]["target_after_marker"])

    def test_cue_diagnostic_covers_both_profiles(self):
        for case in (*held.CASES, *corrected_voice.CASES):
            with self.subTest(prompt=case.text):
                cue = held.correction_evidence(case, case.text.replace("|", " "))
                if "|" in case.text:
                    self.assertTrue(cue["target_after_marker"])
                    partial = held.correction_evidence(case, case.text.split("|")[0])
                    self.assertFalse(partial["target_after_marker"])
                else:
                    self.assertIsNone(cue)


if __name__ == "__main__":
    unittest.main()
