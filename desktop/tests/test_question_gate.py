"""Pure fixture and scoring checks. Run python3 tests/test_question_gate.py."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import question_gate as q


class QuestionGate(unittest.TestCase):
    def test_per_clip_and_session_hashes_checked_independently(self):
        case = q.heldout_voice.Case("question", "Why?")
        clip = bytes(q.FRAME)
        digest = sha256(clip).hexdigest()
        header = dict(voice="espeak", fixtures=1, pcm_sha256=digest)
        turn = dict(turn=1, kind=case.kind, reference=case.text, pcm_sha256=digest)
        lines = [header, turn, dict(summary=True, turns=1), dict(status="completed")]

        def load():
            with patch.object(Path, "read_text", return_value="\n".join(map(json.dumps, lines))):
                return q.load("qwen", {(case,): [clip]})

        with patch.dict(q.SAMPLES, qwen=("synthetic", (case,))), \
                patch.object(Path, "stat", return_value=SimpleNamespace(st_size=512)):
            self.assertEqual(load(), ([turn], [clip], digest))
            for record in (header, turn):
                with patch.dict(record, pcm_sha256="0" * 64), self.assertRaises(q.Check):
                    load()

    @staticmethod
    def simulate(row, end=1220, phases=16):
        result = dict(end_ms=end, quiet_ms=160, pairs=[dict(rounds=1)] * phases)
        with patch.object(q.subprocess, "check_output", return_value=json.dumps(result)):
            return q.simulate("unused", row, bytes(50 * q.FRAME))

    def test_only_the_last_matching_suffix_survives(self):
        row = dict(kind="question", partials=[[400, "Why?"], [600, "Why."],
                                              [810.6, "Why?"], [1000, "Why?"]],
                   final_ms=1400.3, heard=["Why?"])
        result = self.simulate(row)
        self.assertEqual(result["exact_suffix_ms"], 590)
        self.assertTrue(result["aligned"])
        row["heard"] = ["Why."]
        self.assertEqual(self.simulate(row)["exact_suffix_ms"], 0)
        for end in (900, 1450, None):
            self.assertFalse(self.simulate(row, end)["aligned"])
        with self.assertRaises(q.Check):
            self.simulate(row, phases=15)

    def test_interrupt_has_no_synthetic_final(self):
        row = dict(kind="restart", partials=[[550, "Explain"]], final_ms=None, heard=[])
        result = self.simulate(row, None)
        self.assertTrue(result["aligned"])
        self.assertEqual((result["terminal_ms"], result["exact_suffix_ms"]), (980, 0))
        self.assertFalse(self.simulate(row, 900)["aligned"])
        row["partials"].append([1000, "Explain more"])
        with self.assertRaises(q.Check):
            self.simulate(row, None)

    def test_net_reuse_does_not_hide_regressions(self):
        def run(lead):
            return dict(attempts=2 if lead else 3, starts_ms=[100, 350],
                        reuse=int(bool(lead)), lead_ms=lead)

        totals = q.metrics([dict(base=run(a), gate=run(b))
                            for a, b in [(0, 200), (50, 0), (130, 90)]])
        self.assertEqual(totals["delta"], dict(attempts=0, lead_ms=110, reused=0,
                                               gained=1, lost=1, later=1, worst_loss_ms=50))


if __name__ == "__main__":
    unittest.main()
