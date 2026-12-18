"""Synthetic private speech packets and a fake observer. No network or app."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mac_mail_voice as m
from test_placement_relay import text
from test_chrome_conversation import audio, transcript, TONE


class VoiceGate(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.clip = TONE * 30
        self.check = AsyncMock(return_value=None)

    async def gate(self, live):
        with patch.object(m, "DIGEST", sha256(self.clip).hexdigest()):
            relay = m.Gate(9041, "synthetic-fixture-only", lambda: None, self.clip,
                           self.check if live else None)
        relay.timing = m.speech.Timing(None, {}, self.clip)
        await relay._asr(text(m.base.UPDATE), True)
        await relay._asr(audio(self.clip[:9600]), True)
        return relay

    async def test_observer_before_explicit_chrome_and_no_arbitrary_live_text(self):
        r = await self.gate(True)
        self.assertFalse(await r._asr(transcript(1, "Open Calculator", 960), False))
        self.assertIsNone(await r._asr(transcript(1, "Hey, can you open?", 1920), False))
        self.check.assert_not_awaited()
        self.assertIsNone(await r._asr(transcript(1, "Hey, can you open Chrome.", 2880), False))
        self.check.assert_awaited_once()
        self.assertFalse(await r._asr(transcript(1, "A secret word", 3840), False))
        with self.assertRaises(m.base.Rejected):
            await r._asr(transcript(1, "Hey can you open Chrome", 3840), False)
        self.assertNotIn("secret", json.dumps(r.trace))
        self.assertTrue(r._chat_claimed)
        self.assertEqual(r.metrics["withheld"], 2)

    async def test_preview_keeps_revisions_and_rejects_wrong_audio_and_early_final(self):
        r = await self.gate(False)
        self.assertIsNone(await r._asr(transcript(1, "Open Calculator", 960), False))
        with self.assertRaises(m.base.Rejected):
            await r._asr(audio(m.SILENCE), True)
        with self.assertRaises(m.base.Rejected):
            await r._asr(text(m.base.COMMIT), True)
        with self.assertRaises(m.base.Rejected):
            await r._asr(transcript(1, " ".join(m.REFERENCE)), False)
        self.check.assert_not_awaited()

    async def test_changed_desktop_vetoes_dispatchable_partial_and_final_fallback(self):
        for final in (False, True):
            self.check.reset_mock()
            self.check.side_effect = [None, False]
            relay = await self.gate(True)
            await relay._asr(transcript(1, "Hey can you open Chrome.", 960), False)
            if final:
                await relay._asr(audio(self.clip[9600:]), True)
                await relay._asr(text(m.base.COMMIT), True)
                packet = transcript(1, " ".join(m.REFERENCE))
            else:
                packet = transcript(1, " ".join(m.REFERENCE[:m.FIRST_ELIGIBLE]), 1920)
            with self.assertRaises(m.base.Rejected):
                await relay._asr(packet, False)
            self.assertEqual(self.check.await_count, 2)
            self.assertEqual(relay.metrics["asr_finals"], 0)

    async def test_forecast_only_after_matching_final_and_no_mail_in_speech(self):
        r = await self.gate(False)
        phrase = text(dict(type="speak", text="Dallas, Austin and Houston weekend highs in Fahrenheit."))
        with self.assertRaises(m.base.Rejected):
            r._tts(phrase, True)
        await r._asr(audio(self.clip[9600:]), True)
        await r._asr(text(m.base.COMMIT), True)
        with self.assertRaises(m.base.Rejected):
            await r._asr(transcript(1, "Open Chrome."), False)
        await r._asr(transcript(1, m.speech.LONG.replace("|", " ")), False)
        with self.assertRaises(m.base.Rejected):
            r._tts(text(dict(type="speak", text="Email from Jeff.")), True)
        r._tts(phrase, True)
        r._tts(audio(TONE), False)
        r._tts(text(dict(type="done")), False)
        self.assertEqual(r.metrics["tts_done"], 1)

    async def test_feed_cannot_send_review_or_other_controller_commands(self):
        ws = SimpleNamespace(send=AsyncMock())
        review = m.Review(ws, None, {}, None)
        for item in ('{"type":"approve","id":1,"allow":true}', '{"type":"text","text":"Open Chrome."}'):
            with self.assertRaises(m.Check):
                await review.send(item)
        ws.send.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
