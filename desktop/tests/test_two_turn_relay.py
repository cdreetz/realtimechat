"""Synthetic frame-level checks. Never start a listener, helper or desktop."""
import asyncio
from hashlib import sha256
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_conversation as conversation
import early_chrome_relay as early
import placement_relay as base
from test_chrome_conversation import FOLLOW, TONE, audio, transcript
from test_placement_relay import text
from two_turn_relay import Guarded, PREVIEW, RIGHT


FIRST = TONE * 60
INTRO = "Open a new Chrome window on the left and explain"
TOPIC = INTRO + " how gravity"
ANSWER = "Gravity pulls objects toward Earth."


class GateTests(unittest.IsolatedAsyncioTestCase):
    def make(self, receipt=RIGHT, first=FIRST, follow=FOLLOW, *, endpoint=False):
        pin = sha256(FIRST).hexdigest()
        with patch.object(conversation, "EARLY_SHA", pin), patch.object(early, "EARLY_SHA", pin), \
                patch.object(conversation, "RIGHT_SHA", sha256(FOLLOW).hexdigest()):
            return Guarded(9041, "synthetic-only-private-test", self.verify, first, follow,
                           self.before_open, self.before_move, receipt, endpoint=endpoint)

    async def asyncSetUp(self):
        self.before_open, self.before_move = AsyncMock(return_value=True), AsyncMock(return_value=None)
        self.verify = Mock(return_value=True)
        self.r = self.make()

    async def start(self):
        await self.r._asr(text(base.UPDATE), True)
        await self.r._asr(audio(FIRST), True)

    async def incoming(self, phrase, samples=None, *, segment=None):
        packet = transcript(segment or self.r.index + 1, phrase, samples)
        before = packet.data
        outcome = await self.r._asr(packet, False)
        self.assertEqual(packet.data, before)
        return outcome

    def voice_socket(self):
        self.r.metrics["tts_connections"] = 1
        self.r.metrics["tts_upgrades"] += 1
        self.r._tts_pumps[asyncio.current_task()] = self.r.index

    def phrase(self, value):
        self.r._tts(text(dict(type="speak", text=value)), True)
        self.r._tts(audio(TONE), False)
        self.r._tts(text(dict(type="done")), False)

    async def opening(self):
        await self.start()
        self.assertFalse(await self.incoming("Open Calculator", 4800))
        self.assertIsNone(await self.incoming(INTRO, 9600))
        self.assertIsNone(await self.incoming(INTRO + " how", 14400))
        self.before_open.assert_not_awaited()
        self.assertIsNone(await self.incoming(TOPIC, 19200))
        self.before_open.assert_awaited_once()
        self.assertFalse(await self.incoming(early.COMMAND, 24000))
        await self.r._asr(text(base.COMMIT), True)
        self.assertIsNone(await self.incoming(early.COMMAND))

    async def second(self):
        await self.opening()
        r = self.r
        r.metrics["chat_requests"] = 1
        r.stream_done, r._reply = True, ANSWER
        self.voice_socket()
        self.phrase(ANSWER)
        r.next_turn()
        self.voice_socket()
        await r._asr(audio(bytes(960 * 11) + FOLLOW + bytes(960 * 18)), True)

    async def commit(self):
        await self.r._asr(text(dict(base.COMMIT, segment=2)), True)

    def test_both_recordings_and_receipt_are_pinned(self):
        for kwargs in (dict(receipt="other output"), dict(first=FIRST[:-960]),
                       dict(follow=bytes(len(FOLLOW))), dict(follow=bytearray(FOLLOW))):
            with self.assertRaises(base.Rejected):
                self.make(**kwargs)

    async def test_pair_then_only_the_second_final_no_early_move(self):
        await self.second()
        for pos, phrase in enumerate(("Move it right.", "Move it left.", "", "Move it right"), 1):
            self.assertFalse(await self.incoming(phrase, pos * 4800))
        self.before_move.assert_not_awaited()
        await self.commit()
        self.assertFalse(await self.incoming("Move it right.", 24000))
        self.before_move.assert_not_awaited()
        self.assertIsNone(await self.incoming("Move it right."))
        self.before_move.assert_awaited_once()
        self.phrase(RIGHT)
        self.assertEqual(self.r.metrics["asr_partials"], 3)
        self.assertEqual(self.r.metrics["withheld"], 7)
        self.assertEqual(self.r.metrics["asr_finals"], 2)
        self.assertEqual(self.r.metrics["tts_done"], 2)
        with self.assertRaises(base.Rejected):
            await self.incoming("Move it right.")
        with self.assertRaises(base.Rejected):
            self.phrase(RIGHT)
        self.before_move.assert_awaited_once()

    async def test_rehearsal_accepts_only_the_fixed_preview_receipt(self):
        self.r = self.make(PREVIEW)
        await self.second()
        await self.commit()
        await self.incoming("MOVE IT RIGHT")
        with self.assertRaises(base.Rejected):
            self.phrase(RIGHT)
        self.phrase("Preview only.")
        with self.assertRaises(base.Rejected):
            self.phrase("No desktop changes. Say something else.")
        self.phrase("No desktop changes.")
        self.assertEqual(" ".join(self.r.voices[1].parts), PREVIEW)

    async def matched_twice(self):
        self.r = self.make(endpoint=True)
        await self.second()
        for phrase, count in (("Move it.", 14400), ("Move it right.", 19200), ("Move it right.", 24000)):
            self.assertIsNone(await self.incoming(phrase, count))
        self.before_move.assert_not_awaited()

    async def test_endpoint_recheck_precedes_third_match_and_final_still_required(self):
        await self.matched_twice()
        self.assertIsNone(await self.incoming("Move it right.", 28800))
        self.before_move.assert_awaited_once()
        with self.assertRaises(base.Rejected):
            self.phrase(RIGHT)
        await self.commit()
        self.assertFalse(await self.incoming("Move it right.", 33600))
        with self.assertRaisesRegex(base.Rejected, "asr_mismatch"):
            await self.incoming("Move it left.")
        self.assertIsNone(await self.incoming("Move it right."))
        self.phrase(RIGHT)
        self.before_move.assert_awaited_once()

    async def test_endpoint_rejects_revisions_missing_audio_and_late_match(self):
        await self.matched_twice()
        for text in ("Move it left.", "Move it", "", "Move it right?", "Move it right and close."):
            with self.assertRaisesRegex(base.Rejected, "asr_mismatch"):
                await self.incoming(text, 28800)
        for count in (24000, 26400, 99999):
            with self.assertRaises(base.Rejected):
                await self.incoming("Move it right.", count)
        await self.commit()
        self.assertFalse(await self.incoming("Move it right.", 28800))
        with self.assertRaisesRegex(base.Rejected, "no_endpoint"):
            await self.incoming("Move it right.")
        self.before_move.assert_not_awaited()

    async def test_endpoint_blocks_missing_observer_and_racing_commit(self):
        await self.matched_twice()
        self.before_move.return_value = False
        with self.assertRaisesRegex(base.Rejected, "observer"):
            await self.incoming("Move it right.", 28800)
        self.before_move.side_effect = self.commit
        with self.assertRaisesRegex(base.Rejected, "late_move"):
            await self.incoming("Move it right.", 28800)
        self.assertEqual(self.r.metrics["asr_finals"], 1)

    async def test_wrong_or_missing_final_never_advances_authority(self):
        await self.second()
        with self.assertRaises(base.Rejected):
            await self.incoming("Move it right.")
        with self.assertRaises(base.Rejected):
            await self.incoming("Move it right.", 4800, segment=1)
        with self.assertRaises(base.Rejected):
            self.phrase(RIGHT)
        await self.commit()
        for bad in ("", "Move it left.", "Move it right?", "Move it right!", "Move it right...",
                    "Move it right.\n", "Move it rıght.", "Move it right now.", early.COMMAND):
            with self.assertRaisesRegex(base.Rejected, "asr_mismatch"):
                await self.incoming(bad)
        self.before_move.assert_not_awaited()
        self.assertEqual(self.r.metrics["asr_finals"], 1)

    async def test_revision_between_prefixes_is_not_ignored(self):
        await self.start()
        await self.incoming(INTRO, 9600)
        with self.assertRaises(base.Rejected):
            await self.incoming(TOPIC.replace("left", "right"), 14400)
        self.before_open.assert_not_awaited()
        await self.r._asr(text(base.COMMIT), True)
        with self.assertRaises(base.Rejected):
            await self.incoming(early.COMMAND)
        self.assertEqual(self.r.metrics["asr_finals"], 0)

    async def test_lost_observer_or_link_and_racing_commit_fail_closed(self):
        await self.start()
        await self.incoming(INTRO, 9600)
        self.before_open.return_value = False
        with self.assertRaisesRegex(base.Rejected, "observer"):
            await self.incoming(TOPIC, 14400)
        self.before_open.reset_mock()
        self.before_open.return_value = True
        self.r = self.make()
        await self.second()
        await self.commit()
        self.before_move.side_effect = RuntimeError("private observer diagnostic")
        with self.assertRaisesRegex(base.Rejected, "^observer$"):
            await self.incoming("Move it right.")
        self.assertEqual(self.r.metrics["asr_finals"], 1)
        self.before_move.side_effect = None
        self.verify.return_value = False
        with self.assertRaisesRegex(base.Rejected, "^tunnel$"):
            await self.incoming("Move it right.")
        self.assertEqual(self.r.metrics["asr_finals"], 1)

    async def test_late_growth_never_arms_after_commit(self):
        await self.start()
        await self.incoming(INTRO, 9600)

        async def seal():
            await self.r._asr(text(base.COMMIT), True)

        self.before_open.side_effect = seal
        with self.assertRaisesRegex(base.Rejected, "late_open"):
            await self.incoming(TOPIC, 14400)
        self.assertEqual(self.r.metrics["asr_partials"], 1)

    async def test_cannot_adopt_new_turn_without_answer_or_change_tts_payload(self):
        await self.opening()
        with self.assertRaises(base.Rejected):
            self.r.next_turn()
        self.r.metrics["chat_requests"] = 1
        self.r.stream_done, self.r._reply = True, ANSWER
        self.voice_socket()
        with self.assertRaises(base.Rejected):
            self.phrase("Arbitrary words about gravity.")
        with self.assertRaises(base.Rejected):
            self.r.next_turn()

    async def test_unknown_input_or_replayed_cursor_even_when_withheld(self):
        await self.second()
        with self.assertRaises(base.Rejected):
            await self.r._asr(audio(TONE), True)
        self.assertFalse(await self.incoming("Move it right", 4800))
        with self.assertRaises(base.Rejected):
            await self.incoming("Move it right", 4800)


if __name__ == "__main__":
    unittest.main()
