"""Prime host, from desktop/ with the speech test Python environment:
python3 tests/test_private_prompt_ab.py
"""
import io
import json
import os
from time import monotonic
import unittest
from unittest.mock import patch

import private_prompt_ab as probe


class PromptAB(unittest.TestCase):
    def test_grid_and_order(self):
        trials = list(probe.schedule(probe.corpus()))
        for controls, n in ((False, 108), (True, 24)):
            selected = [t for t in trials if (t[1] == "control") == controls]
            self.assertEqual(sum(len(t[2]) for t in selected), n)
            self.assertEqual(sum(t[3][0] == "base" for t in selected), len(selected) // 2)
        order = {}
        for _, profile, turns, arms in trials:
            self.assertEqual(set(arms), set(probe.SYSTEM))
            order.setdefault((profile, turns), []).append(arms[0])
        self.assertEqual(len(order), 16)
        for first, second, third in order.values():
            self.assertEqual(first, third)
            self.assertNotEqual(first, second)

    def test_history_is_per_arm_and_never_supplies_gold_answers(self):
        for _, profile, turns, arms in probe.schedule(probe.corpus()):
            for arm in arms:
                seen = []

                def ask(body):
                    seen.append(body)
                    return f"reply {arm} {len(seen)}", 1, 2

                probe.session(ask, turns, arm, profile == "control")
                messages = [{"role": "system", "content": probe.SYSTEM[arm]}]
                self.assertEqual(len(seen), len(turns))
                for i, (turn, body) in enumerate(zip(turns, seen), 1):
                    messages.append({"role": "user", "content": turn.text})
                    self.assertEqual(body, {"stream": True, "max_completion_tokens": 768,
                                            "messages": messages, "model": "qwen"})
                    messages.append({"role": "assistant", "content": f"reply {arm} {i}"})

    def test_follow_requires_preceding_correct_answer(self):
        pair = probe.corpus()["clean"][:2]
        responses = iter(("unknown", pair[1].target))
        first, second = probe.session(lambda _: (next(responses), 1, 2), pair, "base", False)
        self.assertFalse(first["hit"])
        self.assertTrue(second["answer_hit"])
        self.assertFalse(second["hit"])
        self.assertEqual(probe.grade(pair[0], "March or June", False), (False, True))
        for case in probe.corpus()["control"]:
            self.assertTrue(probe.grade(case, case.target, True)[0])
            self.assertFalse(probe.grade(case, "not " + case.target, True)[0])

    def test_bounded_completed_stream_only(self):
        def event(delta, reason=None):
            msg = {"choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
            return b"data: " + json.dumps(msg).encode() + b"\n\n"

        begin = event({"role": "assistant", "content": "one"})
        end = event({}, "stop") + b"data: [DONE]\r\n\r\n"
        self.assertEqual(probe.decode(io.BytesIO(begin + end), monotonic())[0], "one")
        for invalid in (begin, begin + b"data: [DONE]\n", end,
                        begin + event({"tool_calls": [{"index": 0}]}) + end,
                        begin + event({}, "length") + end,
                        b'data: {"error":{"code":"no"}}\n', b"a" * 65537):
            with self.assertRaises(probe.Invalid):
                probe.decode(io.BytesIO(invalid), monotonic())

    def test_dedicated_local_port_never_receives_credentials(self):
        env = {"RT_REMOTE_MODEL": "qwen", "RT_REMOTE_API_KEY": "x" * 32,
               "RT_REMOTE_BASE_URL": "https://example.invalid/v1"}
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(probe.Invalid):
                probe.connection(None)
            conn, headers = probe.connection(8121)
            self.assertEqual((conn.host, conn.port), ("127.0.0.1", 8121))
            self.assertNotIn("Authorization", headers)
            conn.close()


if __name__ == "__main__":
    unittest.main()
