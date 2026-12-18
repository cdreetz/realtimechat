"""Synthetic checks for compare_continuous.py. No inference or external packages."""
import unittest

from compare_continuous import compare, stats, validate


def fixture(workers=True, offset=0, blocks=4):
    rows = []
    for block in range(blocks):
        name, result = ("three", 6) if block % 2 else ("two", 4)
        for prompt, answer, interrupt in [
            (name, result, None), ("follow", result + 1, None), ("two", 4, None),
            ("story", None, "pcm" if block % 2 else "token"), ("two", 4, None)
        ]:
            overlap = int(workers and not rows)
            rows.append(dict(
                turn=len(rows) + 1, prompt=prompt, heard=prompt, expected=answer, interrupt=interrupt,
                hit=True if answer else None, interrupted_stream=bool(interrupt),
                first_transcript_ms=10, final_ms=500, fixture_ms=1200,
                final_to_token_ms=20 + offset, final_to_pcm_ms=200 + offset,
                token_to_pcm_ms=180, final_to_reply_ms=None if interrupt else 100,
                planner_attempts=1, speculative_attempts=1, plan_reused=True, planner_starts_ms=[300],
                worker_overlap=bool(overlap), worker_overlap_ms=dict(
                    fixture=overlap, final_to_token=overlap, final_to_pcm=overlap, token_to_pcm=0)))
    n = blocks * 4

    def constant(number):
        return dict(n=n, median=number, p95=number, max=number)

    summary = dict(
        summary=True, turns=len(rows), workers_enabled=workers, workers=blocks if workers else 0,
        worker_overlap_turns=int(workers), worker_wait_turns=dict(
            final_to_token=int(workers), final_to_pcm=int(workers), token_to_pcm=0),
        arithmetic=[blocks * 3] * 2, context=[blocks] * 2, interrupted_streams=[blocks] * 2,
        planner=dict(turns=n, attempts=n, reused=n, speculative=n, discarded=0),
        final_to_token_ms=constant(20 + offset), final_to_pcm_ms=constant(200 + offset),
        token_to_pcm_ms=constant(180), final_to_reply_ms=constant(100))
    return [*rows, summary, dict(status="passed")]


class ComparatorTests(unittest.TestCase):
    def test_order_transcript_changes_and_signed_paired_times(self):
        candidate = fixture(offset=-5)
        candidate[10]["heard"] = "different"
        result = compare(validate(fixture()), validate(candidate), "BA")
        self.assertEqual(result["order"], "BA")
        self.assertEqual(result["matched_heard"], 15)
        self.assertEqual(result["changed_heard_turns"], [11])
        self.assertEqual(result["candidate"]["turn_11"]["final_to_pcm_ms"], 195)
        self.assertEqual(result["baseline"]["planner_all"]["attempts"], 20)
        self.assertEqual(result["baseline"]["planner_ordinary"]["reused"], 16)
        self.assertEqual(result["paired_delta"]["final_to_token_ms"]["median"], -5)
        self.assertEqual(result["matched_heard_delta"]["final_to_pcm_ms"]["n"], 15)
        self.assertEqual(stats(range(1, 21))["p95"], 19)

    def test_incomplete_failed_out_of_order_or_inconsistent(self):
        for index, key, replacement in [
            (-1, "status", "failed"), (0, "turn", 2), (1, "prompt", "two"),
            (0, "hit", False), (0, "heard", ""), (0, "plan_reused", False),
            (0, "final_to_pcm_ms", None), (0, "final_to_token_ms", float("nan")),
            (-2, "turns", 60), (-2, "worker_overlap_turns", 0),
            (-2, "final_to_token_ms", {}), (-2, "arithmetic", [11, 12]),
        ]:
            rows = fixture()
            rows[index][key] = replacement
            with self.subTest(field=key), self.assertRaises(ValueError):
                validate(rows)
        with self.assertRaises(ValueError):
            validate(fixture()[:-1])

    def test_comparison_rejects_different_workload_or_mode(self):
        for other in (fixture(workers=False), fixture(blocks=5)):
            with self.assertRaises(ValueError):
                compare(validate(fixture()), validate(other))


if __name__ == "__main__":
    unittest.main()
