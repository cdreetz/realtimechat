"""Numeric action markers for the pinned remote_action speech probe."""
import asyncio
import json
import unittest
from unittest.mock import patch

import remote_action as action


class Markers(unittest.TestCase):
    def test_number_only_nonempty_updates_including_repetitions(self):
        trace = action.PartialTrace()
        for index, text in enumerate(["", "  ", "Open", "Open", "AND Calculator!",
                                      "Calculator", "Calculator, and ...", "secret-value"]):
            trace.observe(11 + index * .02, text)
        result = trace.result(11)
        self.assertEqual(result, dict(partials=6, partial_ms=[40, 60, 80, 100, 120, 140],
                                      first_partial_ms=40, first_calculator_partial=3,
                                      first_calculator_and_partial=5,
                                      first_calculator_ms=80, first_calculator_and_ms=120))
        self.assertNotIn("secret-value", repr(vars(trace)))

    def test_missing_or_simultaneous_markers(self):
        trace = action.PartialTrace()
        with self.assertRaises(action.Check):
            trace.result(0)
        trace.observe(.01, "Calculators AND other")
        self.assertIsNone(trace.result(0)["first_calculator_partial"])
        trace.observe(.02, "OPEN THE CALCULATOR & editor")
        self.assertIsNone(trace.result(0)["first_calculator_and_partial"])
        trace = action.PartialTrace()
        trace.observe(1, "Calculator. And")
        self.assertEqual(trace.result(0)["first_calculator_and_partial"], 1)

    def test_final_and_post_action_partials_do_not_shift_dispatch(self):
        class Socket:
            async def send(self, data):
                self.sent = json.loads(data)

            async def recv(self):
                self.time, item = next(events)
                return json.dumps(item)

        def stream():
            yield .1, dict(type="state", state="hearing")
            for seconds, text in [(.7, "Open"), (.9, ""), (1.2, "Calculator and")]:
                yield seconds, dict(type="transcript", final=False, text=text)
            for index, op in enumerate(action.EXPECTED):
                base = 1.21 + index
                msg = dict(type="action", action=op, early=index == 0, id=index)
                yield base, dict(msg, status="running")
                if index == 0:
                    yield 1.22, dict(type="transcript", final=False, text="private-marker")
                    yield 1.23, dict(msg, status="done", detail=action.PREVIEW)
                    yield 2.2, dict(type="transcript", final=True, text="final-marker")
                else:
                    yield base + .01, dict(msg, status="done", detail=action.PREVIEW)
            yield 3.3, dict(type="reply", final=True, text=action.PREVIEW)
            yield 3.4, dict(type="mic", enabled=False)
            yield 3.5, dict(type="clear_audio")
            yield 3.6, dict(type="state", state="idle")

        events = iter(stream())
        ws = Socket()
        ws.time = 0
        with patch.object(action, "monotonic", lambda: ws.time):
            result = asyncio.run(action.measure(ws, b""))
        self.assertEqual(result["partial_ms"], [700, 1200, 1220])
        self.assertEqual(result["first_calculator_and_partial"], 2)
        self.assertEqual(result["partial_to_dispatch_ms"], 10)
        self.assertEqual(result["dispatch_to_done_ms"], 20)
        self.assertEqual(result["before_final_ms"], 970)
        self.assertEqual(ws.sent, {"type": "stop"})
        self.assertNotIn("marker", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
