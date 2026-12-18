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
    async def exercise(self, spoken="Move it right.", action=None):
        forecast = [event for event in stream() if event[0] <= 5420]
        target = action or c.layout.RIGHT
        ws = TwoTurns(forecast + [
            (60, dict(type="clear_audio")), (60, dict(type="state", state="hearing")),
            (810, dict(type="transcript", text="Move it", final=False)),
            (1320, dict(type="transcript", text=spoken, final=True)),
            (1321, dict(type="state", state="thinking")),
            (1322, step("running", False, target, 2)), (1324, step("done", False, target, 2)),
            (1324, dict(type="reply", text=c.early.PREVIEW, final=False)),
            (1325, dict(type="reply", text=c.early.PREVIEW, final=True)),
            (1325, dict(type="state", state="listening")),
            (1450, TONE), (1460, c.SILENCE),
            (1490, dict(type="mic", enabled=False)), (1490, dict(type="clear_audio")),
            (1490, dict(type="state", state="idle")), (1491, dict(type="heartbeat", id=1)),
        ])
        relay = SimpleNamespace(index=0, _reply=ANSWER, voices=[], failed=asyncio.Event(),
                                stream_done=True, segments=[SimpleNamespace(partials=3, commit_to_final_ms=130),
                                                            SimpleNamespace(partials=1, commit_to_final_ms=90)])
        relay.next_turn = lambda: setattr(relay, "index", 1)
        for reply, data in [(ANSWER, c.SILENCE + TONE), (c.early.PREVIEW, TONE + c.SILENCE)]:
            voice = c.Voice()
            voice.observe(text(dict(type="speak", text=reply)), True)
            voice.observe(audio(data), False)
            voice.observe(text(dict(type="done")), False)
            relay.voices.append(voice)
        row = {}
        with patch.object(c.early, "feed", ws.feed), patch.object(c.early, "ms", lambda _: ws.now), \
                patch.object(c, "ms", lambda _: ws.now):
            await c.conversation(ws, relay, PCM, FOLLOW, row)
        self.assertEqual(ws.events, [])
        self.assertEqual(ws.sent, [dict(type="stop"), dict(type="heartbeat", id=1)])
        self.assertNotIn("transcript", json.dumps(row))
        self.assertNotIn("sensitive", json.dumps(row))
        for turn in ("first", "follow"):
            self.assertEqual(row[turn]["audio_ms"], 40)
            self.assertTrue(row[turn]["complete"])
        self.assertEqual(row["follow"]["final_to_dispatch_ms"], 2)

    async def test_uninterrupted_mic_and_both_replies_drained(self):
        await self.exercise()

    async def test_wrong_followup_and_sibling_launch_rejected(self):
        with self.assertRaises(c.Check):
            await self.exercise("Move it left.")
        with self.assertRaises(c.Check):
            await self.exercise(action=c.layout.NEW)


if __name__ == "__main__":
    unittest.main()
