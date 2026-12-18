"""Offline packet tests. No provider, forecast lookup, launcher or native input."""
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import forecast_voice as f
from forecast import HEADER


PCM = f.SILENCE * 100
SPEECH = b"\x80\x00" * 24000
LEAD = f.LONG.split("|")[0]
MORE = LEAD + " and find the last email"
WEATHER = HEADER + "".join(f" {city}, Saturday, high of 80. Sunday, high of 79."
                            for city in ("Dallas", "Austin", "Houston"))
REVIEW = "Open mail.google.com in Chrome. This may enter browser history. No message will be read."


def action(target, ident, status, detail="", early=False):
    return dict(type="action", action=target, id=ident, status=status, detail=detail, early=early, ms=1)


def packets(*, early=True, live=False, extended=True, done=1530):
    packets = [
        (80, dict(type="clear_audio")),
        (80, dict(type="state", state="hearing")),
        (1200, dict(type="transcript", text=LEAD if extended else "Find the last", final=False)),
        (1500, dict(type="transcript", text=MORE if extended else f.MIXED, final=False)),
        (2300, dict(type="transcript", text=f.LONG.replace("|", " ") if extended else f.MIXED, final=True)),
        (2301, dict(type="state", state="thinking")),
        (2305, action(dict(f.MAIL, text="From: Jeff"), 2, "approval", REVIEW) if live else
         action(f.MAIL, 2, "done", f.PREVIEW)),
        (2306, action(f.FORECAST, 3, "running", "National Weather Service")),
        (2400, action(f.FORECAST, 3, "done", "National Weather Service")),
        (2401, dict(type="reply", text=WEATHER, final=False)),
        (2402, dict(type="reply", text=WEATHER, final=True)),
        (2403, dict(type="state", state="listening")),
        (2440, SPEECH),
    ]
    if extended:
        packets += [
            (1510 if early else 2303, action(f.CHROME, 1, "running", early=early)),
            (done, action(f.CHROME, 1, "done", next(iter(f.VERIFIED)) if live else f.CHROME_PREVIEW, early)),
        ]
    return sorted(packets, key=lambda entry: entry[0])


class Wire:
    """Drive the existing receive, timing and speech checks on a virtual clock."""
    def __init__(self, events, voice):
        self.events = list(events)
        self.voice = voice
        self.now = 0
        self.ready = asyncio.Event()

    async def feed(self, timing, data, start):
        self.timing = timing
        self.frames = iter(enumerate(range(0, len(PCM), 960)))
        self.next_frame = next(self.frames)
        timing.mark("asr_first_pcm")
        self.ready.set()

    async def send(self, frame):
        # There must be no review decisions on this interface.
        assert isinstance(frame, bytes) and len(frame) == 960

    async def recv(self):
        await self.ready.wait()
        at, item = self.events.pop(0)
        while self.next_frame and self.next_frame[0] * 20 <= at:
            i, offset = self.next_frame
            self.now = i * .02
            await self.timing.send(PCM[offset:offset + 960])
            self.next_frame = next(self.frames, None)
        self.now = at / 1000
        if isinstance(item, bytes):
            return item
        if item["type"] == "transcript":
            if item["final"]:
                self.timing.asr(dict(type="input_audio_buffer.commit", segment=1), True, self.now - .1)
            self.timing.asr(dict(item, segment=1), False, self.now - .01)
        return json.dumps(item)


class Mixed(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, events, *, extended=True, live=False, spoken=None):
        voice = f.Voice()
        voice.parts = [spoken or f.expected_speech(WEATHER)]
        voice.done, voice.size = 1, len(SPEECH)
        voice.first_speak, voice.first_pcm = 2.410, 2.430
        voice.digest.update(SPEECH)
        relay = SimpleNamespace(voices=[voice])
        wire = Wire(events, voice)
        self.row = dict(mixed=True, extended=extended, model_starts=0)
        with patch.object(f, "feed", wire.feed), patch.object(f, "monotonic", lambda: wire.now):
            pending = await f.spoken_forecast(wire, relay, self.row, PCM, 0, live=live)
        self.assertFalse(wire.events)
        self.assertNotIn("jeff", json.dumps(self.row).lower())
        self.assertEqual(self.row["model_starts"], 0)
        self.assertTrue(self.row["summary"] and self.row["mail_recognized"])
        self.assertEqual(self.row["complete_phrases"], 1)
        return pending

    async def test_early_or_final_dispatch_and_independent_receipt(self):
        for early, done in [(True, 1530), (True, 2320), (False, 2430)]:
            with self.subTest(early=early, done=done):
                self.assertIsNone(await self.exercise(packets(early=early, done=done)))
                self.assertTrue(self.row["mail_preview"] and self.row["chrome_preview"])
                self.assertIs(self.row["chrome_early"], early)
                self.assertEqual(self.row["chrome_before_final_ms"], 790 if early else -3)
                self.assertEqual(self.row["chrome_before_input_end_ms"], 470 if early else -323)
                self.assertEqual(self.row["chrome_done_before_final_ms"], 2300 - done)

    async def test_explicit_live_returns_pending_review_without_deciding(self):
        self.assertEqual(await self.exercise(packets(live=True, done=2430), live=True), 2)
        self.assertFalse(self.row["chrome_preview"])
        self.assertTrue(self.row["mail_approval"])
        for live in (True, False):
            with self.assertRaises(f.Check):
                await self.exercise(packets(live=not live), live=live)
        with self.assertRaises(f.Check):
            await self.exercise(packets(live=True), live=1)

    async def test_short_mixed_has_no_activation_or_review(self):
        self.assertIsNone(await self.exercise(packets(extended=False), extended=False))
        self.assertTrue(self.row["mail_preview"])
        self.assertNotIn("chrome_running_ms", self.row)
        with self.assertRaises(f.Check):
            await self.exercise(packets(), extended=False)
        with self.assertRaises(f.Check):
            await self.exercise(packets(extended=False), extended=False, live=True)

    async def test_unexpected_or_unsafe_packets_fail(self):
        for at, changes in [
            (1200, dict(text=MORE)),
            (1500, dict(text="Open Chrome.")),
            (1510, dict(early=False)),
            (1510, dict(action=dict(f.CHROME, mode="new_window"))),
            (1530, dict(detail="Opened Chrome.")),
            (1530, dict(id=7)),
            (1530, dict(status="cancelled")),
            (2305, dict(early=True)),
            (2305, dict(action=dict(f.MAIL, text="From: Jeff"))),
            (2305, dict(id=1)),
            (2306, dict(id=1)),
            (2400, dict(sender="Jeff")),
        ]:
            with self.subTest(at=at, fields=list(changes)), self.assertRaises((f.Check, AssertionError)):
                events = packets()
                dict(events)[at].update(changes)
                await self.exercise(events)
        for extra in (action(f.CHROME, 1, "running", early=True),
                      action(f.CHROME, 1, "done", f.CHROME_PREVIEW, True),
                      action(f.MAIL, 2, "done", f.PREVIEW), dict(type="metric", label="Model start")):
            events = packets()
            events.insert(6, (1540, extra))
            with self.assertRaises(f.Check):
                await self.exercise(events)
        with self.assertRaises(f.Check):
            await self.exercise(packets(), spoken="Unexpected speech.")

    async def test_live_needs_accurate_review_and_a_verified_receipt(self):
        for at, change in [(1530, dict(detail=f.CHROME_PREVIEW)),
                           (2305, dict(detail="Open Gmail.")),
                           (2305, dict(action=dict(f.MAIL, text="From: Someone Else"))),
                           (2305, dict(status="done"))]:
            events = packets(live=True)
            dict(events)[at].update(change)
            with self.assertRaises(f.Check):
                await self.exercise(events, live=True)

    def test_sender_or_purpose_is_no_extra_early_evidence(self):
        trace = f.ChromeTrace(SimpleNamespace(start=0), {}, False)
        for tail in ("", " Jeff", " Jeff so I can write a response"):
            trace.observe(MORE + " from" + tail)
            self.assertFalse(trace.growth)


if __name__ == "__main__":
    unittest.main()
