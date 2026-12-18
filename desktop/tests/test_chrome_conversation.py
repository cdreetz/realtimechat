"""Offline synthetic packets only. No launcher, network, devices or model."""
import asyncio
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_conversation as c
from test_early_chrome_voice import ANSWER, PCM, Wire, step, stream
from test_placement_relay import Writer, reader, text

TONE = b"\x80\x00" * 480
FOLLOW = TONE * 48


def audio(pcm):
    return c.base.Frame(True, c.base.OP_BINARY, pcm)


def transcript(segment, value, progress=None):
    event = dict(type="transcript", segment=segment, text=value, final=progress is None)
    if progress is not None:
        event["decoded_samples"] = progress
    return text(event)


class Pins(unittest.TestCase):
    def test_private_short_clip_only_and_verified_helpers(self):
        digest = sha256(FOLLOW).hexdigest()
        with tempfile.TemporaryDirectory() as root, patch.object(c, "RIGHT_SHA", digest):
            path = Path(root) / "right.pcm"
            path.write_bytes(FOLLOW)
            path.chmod(0o600)
            self.assertEqual(c.read_follow(path), FOLLOW)
            with self.assertRaises(c.Check):
                c.verified(path)
            with patch.dict(c.HELPERS, {digest: 42}):
                self.assertEqual(c.verified(path), 42)
            link = Path(root) / "link"
            link.symlink_to(path)
            with self.assertRaises(OSError):
                c.read_follow(link)
            path.chmod(0o644)
            with self.assertRaises(c.Check):
                c.read_follow(path)
            path.chmod(0o600)
            for wrong in (FOLLOW[:-2], FOLLOW + TONE, bytes(len(FOLLOW))):
                path.write_bytes(wrong)
                with self.assertRaises(c.Check):
                    c.read_follow(path)

    def test_bounded_preroll_cannot_hide_other_audio(self):
        seg = c.Segment(FOLLOW, True)
        seg.append(c.SILENCE * 13 + TONE * 2)
        with self.assertRaises(c.base.Rejected):
            seg.finish()
        with self.assertRaises(c.base.Rejected):
            seg.append(c.SILENCE)
        seg.append(FOLLOW[1920:] + c.SILENCE * 8)
        seg.finish()
        with self.assertRaises(c.base.Rejected):
            seg.append(c.SILENCE)
        with self.assertRaises(c.base.Rejected):
            c.Segment(FOLLOW, True).append(c.SILENCE * 16 + TONE)

    def test_motion_diagnostic_keeps_no_words_or_hashes(self):
        for ok in ("Move it right.", "MOVE IT RIGHT", "move it right!"):
            self.assertTrue(c.exact_motion(ok))
        for wrong in ("Move it, right.", "Move it right...", "Move it right now", "Move it write.",
                      "Don't move it right.", "Move it left.", ""):
            self.assertFalse(c.exact_motion(wrong))
        seg = c.Segment(FOLLOW, True)
        seg.start = 100.0
        seg.append(c.SILENCE * 12 + FOLLOW)
        with patch.object(c, "ms", side_effect=[970, 1110, 1360]), \
                patch.object(c, "monotonic", return_value=101.30):
            seg.observe("private unrecognized words", 24000)
            seg.observe("Move it right.", 28800)
            seg.append(c.SILENCE * 18)
            seg.finish()
            seg.observe("Move it right.", 33600)
        row = dict(last_audible_sent_ms=920.35)
        seg.report(row)
        self.assertEqual(row["preroll_ms"], 240)
        self.assertEqual(row["commit_ms"], 1300)
        self.assertEqual(row["audio_end_to_commit_ms"], 379.65)
        trace = row["gateway_trace"]
        self.assertEqual([p["crossed_commit"] for p in trace], [False, False, True])
        self.assertEqual([p["exact"] for p in trace], [False, True, True])
        self.assertEqual(trace[-1], dict(elapsed_ms=1360, exact=True, decoded_samples=33600,
                                       advance_samples=4800, sent_samples=37440, lag_ms=160,
                                       crossed_commit=True))
        self.assertNotIn("private", json.dumps(row))
        self.assertNotIn("right", json.dumps(row).lower())
        self.assertNotIn("sha", json.dumps(row))


class ObserverTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with patch.object(c, "EARLY_SHA", sha256(PCM).hexdigest()), \
                patch.object(c, "RIGHT_SHA", sha256(FOLLOW).hexdigest()):
            self.obs = c.Observer(9041, "synthetic-test-secret", lambda: None, PCM, FOLLOW)
        await self.obs._asr(text(c.base.UPDATE), True)
        await self.obs._asr(audio(PCM), True)

    async def test_unfiltered_frames_and_per_segment_audio_cursor(self):
        r = self.obs
        for i, phrase in enumerate(("", "Open Calendar.", "Cancel.", c.early.PROMPT), 1):
            raw = transcript(1, phrase, i * 480)
            original = raw.data
            self.assertIsNone(await r._asr(raw, False))
            self.assertEqual(raw.data, original)
        for forged in (transcript(1, "early"), transcript(1, "stale", 480),
                       transcript(2, "next", 2400), transcript(1, "future", len(PCM))):
            with self.assertRaises(c.base.Rejected):
                await r._asr(forged, False)
        await r._asr(text(c.base.COMMIT), True)
        await r._asr(transcript(1, c.early.PROMPT), False)
        with self.assertRaises(c.base.Rejected):
            r.next_turn()
        r.metrics.update(chat_requests=1, tts_connections=1, tts_upgrades=1, tts_speaks=1, tts_done=1)
        r.stream_done = True
        r.next_turn()
        await r._asr(audio(c.SILENCE * 10 + FOLLOW + c.SILENCE * 15), True)
        with self.assertRaises(c.base.Rejected):
            await r._asr(transcript(1, "late", 2400), False)
        await r._asr(transcript(2, "Move it", 480), False)
        await r._asr(text(dict(c.base.COMMIT, segment=2)), True)
        await r._asr(transcript(2, "Move it right."), False)
        with self.assertRaises(c.base.Rejected):
            await r._asr(transcript(2, "Duplicate"), False)
        self.assertEqual(r.metrics["withheld"], 0)
        self.assertEqual(r.metrics["asr_finals"], 2)
        self.assertEqual(r.metrics["asr_partials"], 5)

    async def test_accepted_voice_upgrade_and_stale_socket(self):
        r = self.obs
        r._reply = ANSWER
        r.metrics.update(chat_requests=1, asr_finals=1, tts_connections=1)
        data = BytesIO()
        for packet in (text(dict(type="speak", text=ANSWER)), c.base.Frame(True, c.base.OP_CLOSE, b"")):
            packet.write(data.write, mask=True)
        await r._pump(reader(data.getvalue()), Writer(), True, False)
        self.assertEqual(r.metrics["tts_upgrades"], 1)
        with self.assertRaises(c.base.Rejected):
            r._tts(text(dict(type="speak", text="Other request.")), True)
        r._tts(audio(TONE), False)
        r._tts(text(dict(type="done")), False)
        r.stream_done = True
        r.next_turn()
        r.metrics["tts_connections"] = 1
        with self.assertRaisesRegex(c.base.Rejected, "stale_voice"):
            r._tts(audio(TONE), False)

    async def test_equal_length_corruption_and_missing_done(self):
        panel = c.Panel(Wire([]))
        panel.reply = ANSWER
        panel.size, panel.digest, panel.audible = len(TONE), sha256(TONE), True
        voice = c.Voice()
        voice.observe(text(dict(type="speak", text=ANSWER)), True)
        voice.observe(audio(TONE), False)
        self.assertFalse(panel.complete(voice, ANSWER))
        voice.observe(text(dict(type="done")), False)
        self.assertTrue(panel.complete(voice, ANSWER))
        panel.digest = sha256(c.SILENCE)
        with self.assertRaises(c.Check):
            panel.complete(voice, ANSWER)


class TwoTurns(Wire):
    async def recv(self):
        result = await super().recv()
        if self.now == 5420:
            # Ensure the second virtual feed owns the clock before onset.
            self.ready.clear()
        return result


class SessionTests(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, spoken="Move it right.", action=None, *, native_receipts=False,
                       motion=None, **hooks):
        forecast = [event for event in stream() if event[0] <= 5420]
        left = "Opened a new Google Chrome window. Placed Google Chrome on the left."
        right = "Placed Google Chrome on the right." if native_receipts else c.early.PREVIEW
        if native_receipts:
            for _, packet in forecast:
                if isinstance(packet, dict) and packet.get("status") == "done":
                    packet["detail"] = left
            hooks.update(left=left, right=right)
        target = action or c.layout.RIGHT
        move = motion if motion is not None else [
            (1322, step("running", False, target, 2)),
            (1324, dict(step("done", False, target, 2), detail=right)),
        ]
        ws = TwoTurns(forecast + sorted([
            (60, dict(type="clear_audio")), (60, dict(type="state", state="hearing")),
            (510, dict(type="transcript", text="Move it", final=False)),
            (1320, dict(type="transcript", text=spoken, final=True)),
            (1321, dict(type="state", state="thinking")),
            *move,
            (1324, dict(type="reply", text=right, final=False)),
            (1325, dict(type="reply", text=right, final=True)),
            (1325, dict(type="state", state="listening")),
            (1450, TONE), (1460, c.SILENCE),
            (1490, dict(type="mic", enabled=False)), (1490, dict(type="clear_audio")),
            (1490, dict(type="state", state="idle")), (1491, dict(type="heartbeat", id=1)),
        ], key=lambda event: event[0]))
        follow_segment = c.Segment(FOLLOW, True)
        follow_segment.partials, follow_segment.commit_to_final_ms = 1, 90
        relay = SimpleNamespace(index=0, _reply=ANSWER, voices=[], failed=asyncio.Event(),
                                stream_done=True, segments=[SimpleNamespace(partials=3, commit_to_final_ms=130),
                                                            follow_segment])
        relay.next_turn = lambda: setattr(relay, "index", 1)
        for reply, data in [(ANSWER, c.SILENCE + TONE), (right, TONE + c.SILENCE)]:
            voice = c.Voice()
            voice.observe(text(dict(type="speak", text=reply)), True)
            voice.observe(audio(data), False)
            voice.observe(text(dict(type="done")), False)
            relay.voices.append(voice)
        row = {}
        with patch.object(c.early, "feed", ws.feed), patch.object(c.early, "ms", lambda _: ws.now), \
                patch.object(c, "ms", lambda _: ws.now):
            await c.conversation(ws, relay, PCM, FOLLOW, row, **hooks)
        self.assertEqual(ws.events, [])
        self.assertEqual(ws.sent, [dict(type="stop"), dict(type="heartbeat", id=1)])
        self.assertNotIn("transcript", json.dumps(row))
        self.assertNotIn("sensitive", json.dumps(row))
        for turn in ("first", "follow"):
            self.assertEqual(row[turn]["audio_ms"], 40)
            self.assertTrue(row[turn]["complete"])
        self.assertEqual(row["follow"]["panel_trace"][0], dict(elapsed_ms=510, exact=False, prefix=True))
        return row["follow"]

    async def test_uninterrupted_mic_and_both_replies_drained(self):
        row = await self.exercise()
        self.assertFalse(row["early"])
        self.assertEqual(row["final_to_dispatch_ms"], 2)

    def endpoint_packets(self, done=1310):
        return [(t, dict(type="transcript", text="Move it right.", final=False))
                for t in (710, 910, 1110)] + [
                    (1300, step("running", True, c.layout.RIGHT, 2)),
                    (done, step("done", True, c.layout.RIGHT, 2))]

    async def test_endpoint_motion_can_finish_before_or_after_final(self):
        for done in (1310, 1323):
            row = await self.exercise(motion=self.endpoint_packets(done), endpoint=True)
            self.assertTrue(row["early"])
            self.assertEqual(row["dispatch_before_final_ms"], 20)
            self.assertEqual(row["done_before_final_ms"], 1320 - done)

    async def test_endpoint_never_masks_missing_evidence_or_invalid_order(self):
        events = self.endpoint_packets()
        with self.assertRaises(c.Check):
            await self.exercise(motion=events)
        with self.assertRaisesRegex(c.Check, "No follow-up dispatch"):
            await self.exercise(endpoint=True)
        for bad in (events[1:], events + events[-1:],
                    events + [(1312, dict(type="reply", text=c.early.PREVIEW, final=False))],
                    events[:3] + [(1300, step("running", True, c.layout.RIGHT, 1))],
                    events[:3] + [(1300, step("running", True, c.layout.NEW, 2))],
                    events[:4] + [(1301, step("done", True, c.layout.RIGHT, 3))]):
            with self.assertRaises(c.Check):
                await self.exercise(motion=bad, endpoint=True)

    async def test_only_ordered_native_receipts_allow_observer_to_continue(self):
        seen = []
        async def left():
            seen.append("left")

        async def right():
            seen.append("right")

        async def reject():
            raise c.Check("Observation refused.")

        await self.exercise(native_receipts=True, after_left=left, after_right=right)
        self.assertEqual(seen, ["left", "right"])
        seen.clear()
        with self.assertRaises(c.Check):
            await self.exercise(native_receipts=True, after_left=reject, after_right=right)
        self.assertFalse(seen)
        with self.assertRaises(c.Check):
            await self.exercise(native_receipts=True, action=c.layout.NEW, after_left=left, after_right=right)
        self.assertEqual(seen, ["left"])

    async def test_wrong_followup_and_sibling_launch_rejected(self):
        with self.assertRaises(c.Check):
            await self.exercise("Move it left.")
        with self.assertRaises(c.Check):
            await self.exercise(action=c.layout.NEW)


if __name__ == "__main__":
    unittest.main()
