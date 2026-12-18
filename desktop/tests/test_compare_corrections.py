"""Synthetic tests only. No binaries, credentials or network needed."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from compare_corrections import CASES, MODELS, compare, main, validate
import hosted_voice


def fixture(index=0, miss=False):
    rows = []
    for n, case in enumerate(CASES, 1):
        restart = case.kind == "restart"
        text = case.text.replace("|", " ")
        hit = not (miss and n == 10)
        row = dict(turn=n, kind=case.kind, reference=text, pcm_sha256=f"{n:064x}",
                   hit=hit, strict_hit=hit, cue_hit=None if restart else True,
                   heard=[] if restart else [text], first_transcript_ms=300,
                   expected=list(case.actions), actions=list(case.actions),
                   completed_actions=list(case.actions), cancelled_actions=[],
                   stop_to_clear_ms=.5 if restart else None, final_ms=None if restart else 2000,
                   final_to_token_ms=None if restart else 40 + index,
                   final_to_pcm_ms=None if restart else 180 + index)
        if case.target:
            row.update(expected_answer=case.target, answer_hit=hit, answer_negated=False,
                       answer_labels=[case.target if hit else "friday"])
        rows.append(row)
    failed = [10] if miss else []
    scores = dict(question=[3, 3], follow=[2 if miss else 3, 3], restart=[2, 2],
                  negative=[2, 2], revision=[2, 2])

    def times(ms):
        return dict(n=6, median=ms, p95=ms, max=ms)

    header = dict(profile="corrected", fixtures=12, remote=True, voice="espeak",
                  planner=MODELS[index], pcm_sha256="a" * 64)
    summary = dict(summary=True, turns=12, remote=True, scores=scores, strict_scores=scores,
                   failed_turns=failed, strict_failed_turns=failed, final_to_token_ms=times(40 + index),
                   final_to_pcm_ms=times(180 + index))
    end = dict(status="failed" if miss else "passed", remote=True, voice="espeak")
    return [header, *rows, summary, end]


def aborted():
    rows = fixture(1, miss=True)
    return [*rows[:11], dict(failed_turn=11, kind="negative", mic_failure="partial_false_stop",
                            completed=10, unscored=2, prior_misses=[10],
                            pcm_sha256=rows[11]["pcm_sha256"]), rows[-1]]


class CorrectionTests(unittest.TestCase):
    def invoke(self, a, b):
        with tempfile.TemporaryDirectory() as home:
            files = [Path(home) / name for name in ("a", "b")]
            for path, rows in zip(files, (a, b)):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            with patch.object(sys, "argv", ["compare", *map(str, files)]), \
                    contextlib.redirect_stdout(io.StringIO()) as output:
                code = main()
            return code, json.loads(output.getvalue())

    def test_deltas_include_misses_and_mismatched_transcripts_are_visible(self):
        candidate = fixture(1, miss=True)
        candidate[1]["heard"][0] += "."
        code, result = self.invoke(fixture(), candidate)
        self.assertEqual(code, 1)
        self.assertEqual(result["b"]["strict_missed"], [10])
        self.assertEqual(result["b"]["scores"]["follow"], [2, 3])
        self.assertEqual(result["changed_dialogue_transcripts"], [1])
        self.assertEqual(result["delta_ms"]["final_to_token_ms"]["n"], 6)
        self.assertEqual(result["delta_ms"]["final_to_pcm_ms"]["median"], 1)
        self.assertEqual(self.invoke(fixture(), fixture(1))[0], 0)

    def test_abort_and_truncation_do_not_become_fast_successes(self):
        for rows, state, pending in ((aborted(), "aborted", [11, 12]),
                                     (fixture(1)[:-1], "incomplete", []),
                                     (fixture(1)[:4], "incomplete", list(range(4, 13)))):
            code, result = self.invoke(fixture(), rows)
            self.assertEqual(code, 2)
            self.assertFalse(result["comparable"])
            self.assertNotIn("delta_ms", result)
            self.assertEqual(result["b"]["state"], state)
            self.assertEqual(result["b"]["unscored"], pending)
            if state == "aborted":
                self.assertEqual(result["b"]["aborted_turn"], 11)
                self.assertTrue(result["b"]["false_stop"])
                self.assertEqual(result["b"]["missed"], [10])

    def test_reject_mismatch_and_contradictory_success(self):
        for i, key, value in [
            (0, "planner", MODELS[0]), (0, "remote", False), (0, "pcm_sha256", "b" * 64),
            (4, "pcm_sha256", "c" * 64), (2, "turn", 1), (2, "kind", "question"),
            (1, "final_to_token_ms", float("nan")), (1, "final_to_pcm_ms", None),
            (1, "final_to_pcm_ms", 2), (1, "answer_negated", True), (2, "cue_hit", False),
            (3, "stop_to_clear_ms", None), (7, "completed_actions", []),
            (-2, "strict_failed_turns", [1]), (-2, "final_to_pcm_ms", {}), (-1, "status", "failed"),
        ]:
            rows = fixture(1)
            rows[i][key] = value
            with self.subTest(field=key):
                self.assertEqual(self.invoke(fixture(), rows)[0], 2)
        rows = aborted()
        rows[-2]["pcm_sha256"] = "e" * 64
        self.assertEqual(self.invoke(fixture(), rows)[0], 2)

    def test_raw_harness_requires_explicit_labels(self):
        raw = fixture(1)
        del raw[0]["planner"]
        with self.assertRaises(ValueError):
            validate(raw)
        result = compare(validate(fixture()), validate(raw, MODELS[1]))
        self.assertTrue(result["comparable"])
        self.assertFalse(result["b"]["tagged"])

    def test_strict_only_miss_is_propagated_to_follow_up(self):
        rows = fixture(1)
        rows[1].update(heard=["I meant June."], cue_hit=False, strict_hit=False)
        rows[2]["strict_hit"] = False
        rows[-2]["strict_failed_turns"] = [1, 2]
        rows[-2]["strict_scores"] = dict(rows[-2]["scores"], question=[2, 3], follow=[2, 3])
        rows[-1]["status"] = "failed"
        code, result = self.invoke(fixture(), rows)
        self.assertEqual(code, 1)
        self.assertEqual(result["b"]["missed"], [])
        self.assertEqual(result["b"]["strict_missed"], [1, 2])

    def test_gateway_credential_boundary(self):
        source = dict(RT_CHAT_BASE_URL="https://api.pinference.ai/api/v1", RT_CHAT_MODEL=MODELS[0],
                      RT_CHAT_API_KEY="fixture-only", RT_PRIME_TEAM_ID="my_team", RT_PIPER_PYTHON="/python",
                      RT_PIPER_MODEL="/voice", RT_WHISPER_MODEL="/asr", OPENAI_API_KEY="unrelated",
                      RT_GATEWAY_STATE_DIR="/state", RT_WORKER_BASE_URL="unexpected", RT_REMOTE_TASKS="server")
        gateway, client = hosted_voice.environments("/home", source)
        self.assertEqual(gateway["RT_CHAT_API_KEY"], "fixture-only")
        self.assertEqual(gateway["RT_PRIME_TEAM_ID"], "my_team")
        self.assertEqual(gateway["RT_REQUIRE_CUDA"], "1")
        self.assertEqual(client["RT_REMOTE_API_KEY"], gateway["RT_GATEWAY_TOKEN"])
        self.assertNotIn("fixture-only", client.values())
        self.assertNotIn("RT_PRIME_TEAM_ID", client)
        for key in ("OPENAI_API_KEY", "RT_GATEWAY_STATE_DIR", "RT_WORKER_BASE_URL", "RT_REMOTE_TASKS"):
            self.assertNotIn(key, gateway | client)
        for field, value in (("RT_CHAT_BASE_URL", "https://example.org/v1"),
                             ("RT_CHAT_MODEL", "unknown"), ("RT_PRIME_TEAM_ID", "bad team")):
            with self.assertRaises(hosted_voice.cv.Check):
                hosted_voice.environments("/home", {**source, field: value})


if __name__ == "__main__":
    unittest.main()
