"""Deterministic controller event traces. No audio device, provider or helper."""
import asyncio
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import remote_stop as stop


PRIVATE = "sensitive-placeholder"
READY = dict(type="ready", live=False, remote=True, local_asr=False, voice=True, mic_prepare=True)
HEARING = (60, dict(type="state", state="hearing"))
MATCH = (630, dict(type="transcript", text="Stop!", final=False))
MUTED = (632, dict(type="mic", enabled=False, reason="spoken_stop", phrase="stop"))
CLEAR = (633, dict(type="clear_audio"))
IDLE = (636, dict(type="state", state="idle"))


class FakeSocket:
    def __init__(self, events):
        self.now = -3000
        self.sent = []
        self.events = iter([(0, dict(type="mic", enabled=True)), *events])

    async def send(self, packet):
        self.sent.append(packet)

    async def recv(self):
        self.now, event = next(self.events)
        return json.dumps(event)

    def clock(self):
        # The 3 s simulated re-arm wait must not enter the measurements.
        return 3 + self.now / 1000


class StopTimingTests(unittest.TestCase):
    def trial(self, *events, timing=True, passed=True, phrase="Stop."):
        ws = FakeSocket(events)
        output = io.StringIO()
        with patch.object(stop, "monotonic", ws.clock), redirect_stdout(output):
            ok = asyncio.run(stop.trial(ws, phrase, [stop.SILENCE], timing=timing, attempt=2))
        self.assertIs(ok, passed)
        self.assertNotIn(PRIVATE, output.getvalue())
        self.assertEqual(json.loads(ws.sent[0]), dict(type="mic", enabled=True))
        if timing:
            self.assertEqual(ws.sent[1], stop.SILENCE)
        row = json.loads(output.getvalue())
        if timing:
            self.assertNotIn("matched", row)
            self.assertNotIn("heard", row)
        return row

    def test_first_nonempty_partial_and_matched_stop_are_distinct(self):
        row = self.trial((54, dict(type="clear_audio")), HEARING,
                         (340, dict(type="transcript", text="  ", final=False)),
                         (410, dict(type="transcript", text=PRIVATE, final=False)),
                         (550, dict(type="transcript", text=PRIVATE, final=False)),
                         MATCH, MUTED, CLEAR, IDLE)
        self.assertEqual(row, dict(phrase="Stop.", final=False, reason_confirmed=True, exact_phrase=True, attempt=2,
                                   hearing_ms=60, first_partial_ms=410, matched_ms=630,
                                   mic_off_ms=632, clear_ms=633, hearing_to_first_partial_ms=350,
                                   first_partial_to_match_ms=220, hearing_to_match_ms=570,
                                   match_to_mic_off_ms=2, mic_off_to_clear_ms=1))

    def test_first_partial_can_trigger_stop_or_be_absent(self):
        row = self.trial(HEARING, MATCH, MUTED, CLEAR, IDLE, phrase="Stop everything.")
        self.assertFalse(row["exact_phrase"])
        self.assertEqual(row["first_partial_ms"], row["matched_ms"])
        self.assertEqual(row["first_partial_to_match_ms"], 0)
        row = self.trial(HEARING, (630, dict(MATCH[1], final=True)),
                         (631, dict(type="state", state="thinking")), MUTED, CLEAR, IDLE)
        self.assertTrue(row["final"])
        self.assertIsNone(row["first_partial_ms"])
        self.assertIsNone(row["first_partial_to_match_ms"])
        self.assertIsNone(row["hearing_to_first_partial_ms"])
        self.assertEqual(row["hearing_to_match_ms"], 570)

    def test_default_report_is_unchanged(self):
        row = self.trial(HEARING, MATCH, MUTED, CLEAR, IDLE, timing=False)
        self.assertEqual(row, dict(phrase="Stop.", matched="stop", final=False, reason_confirmed=True,
                                   mic_off_ms=632, clear_ms=633))

    def test_preparation_delay_and_start_are_separate_from_clip_latency(self):
        previous = 0
        for delay in (0, 250, 1000):
            ws = FakeSocket([HEARING, MATCH, MUTED, CLEAR, IDLE])
            # Simulate a 2 ms scheduling overshoot and 7 ms acknowledgement.
            ws.now = -delay - 9
            slept = []

            async def permission(seconds):
                self.assertEqual(len(ws.sent), 1)
                self.assertEqual(json.loads(ws.sent[0])["type"], "mic_prepare")
                slept.append(seconds)
                ws.now += 1000 * seconds + 2

            output = io.StringIO()
            with patch.object(stop, "monotonic", ws.clock), patch.object(stop.asyncio, "sleep", permission), \
                    redirect_stdout(output):
                ok = asyncio.run(stop.trial(ws, "Stop.", [stop.SILENCE], timing=True,
                                            prepare_ms=delay, ready=READY))
            self.assertTrue(ok)
            self.assertEqual(slept, [delay / 1000])
            prepare, start, pcm = ws.sent
            request = json.loads(prepare)["id"]
            self.assertGreater(request, previous)
            previous = request
            self.assertEqual(json.loads(start), dict(type="mic_start", id=request))
            self.assertEqual(pcm, stop.SILENCE)
            row = json.loads(output.getvalue())
            self.assertEqual(row["prepare_ms"], delay)
            self.assertEqual(row["prepare_to_mic_enabled_ms"], delay + 9)
            self.assertEqual(row["start_to_mic_enabled_ms"], 7)
            self.assertEqual(row["first_partial_ms"], 630)
            self.assertEqual(row["clear_ms"], 633)

    def test_preparation_never_falls_back_or_sends_to_an_unverified_session(self):
        legacy = {k: v for k, v in READY.items() if k != "mic_prepare"}
        for timing, delay, ready in [
            (True, -1, READY), (True, 1001, READY), (True, 0.5, READY), (False, 0, READY),
            (True, 0, legacy), (True, 0, dict(READY, mic_prepare=1)), (True, 0, dict(READY, remote=False)),
            (True, 0, dict(READY, live=True)), (True, 0, dict(READY, local_asr=True)),
            (True, 0, dict(READY, voice=False)), (True, 0, None),
        ]:
            ws = FakeSocket([])
            with self.assertRaises(stop.Check):
                asyncio.run(stop.trial(ws, "Stop.", [stop.SILENCE], timing=timing,
                                       prepare_ms=delay, ready=ready))
            self.assertEqual(ws.sent, [])

    def test_legacy_timing_still_uses_mic_even_when_preparation_is_supported(self):
        ws = FakeSocket([HEARING, MATCH, MUTED, CLEAR, IDLE])
        with patch.object(stop, "monotonic", ws.clock), patch.object(stop, "report") as report:
            self.assertTrue(asyncio.run(stop.trial(ws, "Stop.", [stop.SILENCE], timing=True, ready=READY)))
        self.assertEqual(json.loads(ws.sent[0]), dict(type="mic", enabled=True))
        self.assertNotIn("prepare_to_mic_enabled_ms", report.call_args.kwargs)

    def test_provider_and_provisional_text_are_private_on_failure(self):
        for timing in (False, True):
            row = self.trial(HEARING, (410, dict(type="transcript", text=PRIVATE, final=False)),
                             (420, dict(type="error", message=PRIVATE)), timing=timing, passed=False)
            self.assertTrue(row["failed"])
            self.assertEqual(row["event"], "error")
            if timing:
                self.assertEqual(row["first_partial_ms"], 410)
                for key in ("matched_ms", "mic_off_ms", "clear_ms", "first_partial_to_match_ms"):
                    self.assertIsNone(row[key])
            else:
                self.assertEqual(row["heard"], "[redacted]")

    def test_no_stale_reason_second_turn_recovery_or_skipped_clear(self):
        for stream in (
            (MATCH, MUTED, CLEAR, IDLE),
            (HEARING, HEARING, MATCH, MUTED, CLEAR, IDLE),
            (HEARING, (90, dict(type="speech_link", state="reconnecting")), MATCH, MUTED, CLEAR, IDLE),
            (HEARING, MATCH, (631, dict(type="transcript", text=PRIVATE, final=False)), MUTED, CLEAR, IDLE),
            (HEARING, MATCH, (632, dict(MUTED[1], reason=PRIVATE)), CLEAR, IDLE),
            (HEARING, MATCH, (632, dict(MUTED[1], phrase=PRIVATE)), CLEAR, IDLE),
            (HEARING, MATCH, MUTED, IDLE),
            (HEARING, MATCH, MUTED, CLEAR, CLEAR, IDLE),
        ):
            with self.assertRaises(stop.Check) as error:
                self.trial(*stream)
            self.assertNotIn(PRIVATE, str(error.exception))


if __name__ == "__main__":
    unittest.main()
