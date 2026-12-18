"""No external connections, microphone input or desktop access."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import early_chrome_relay as e
import placement_relay as r
from test_placement_relay import text, transcript, body

PCM = bytes(100 * 960)
FIRST = "Open a new Chrome window on the left and explain"
SECOND = FIRST + " how gravity"


def partial(phrase, samples):
    return text(dict(type="transcript", text=phrase, final=False, decoded_samples=samples, segment=1))


class Early(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.admit = AsyncMock(return_value=True)
        with patch.object(e, "EARLY_SHA", sha256(PCM).hexdigest()):
            self.relay = e.EarlyRelay(9041, "test-only-private-token", PCM,
                                      verify_tunnel=lambda: True, before_action=self.admit)
        await self.relay._asr(text(r.UPDATE), True)
        await self.relay._asr(r.Frame(True, r.OP_BINARY, PCM), True)

    async def receive(self, phrase, samples):
        return await self.relay._asr(partial(phrase, samples), False)

    async def test_discard_noise_then_allow_prefix_and_exactly_one_final(self):
        self.assertFalse(await self.receive("Open Chrome", 24000))
        self.assertIsNone(await self.receive(FIRST, 28800))
        self.assertIsNone(await self.receive(FIRST + " how", 33600))
        self.admit.assert_not_awaited()
        self.assertIsNone(await self.receive(SECOND, 38400))
        self.admit.assert_awaited_once()
        self.assertFalse(await self.receive(e.COMMAND, 43200))
        await self.relay._asr(text(r.COMMIT), True)
        with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
            await self.relay._asr(transcript(e.COMMAND.replace("left", "right"), True), False)
        self.assertIsNone(await self.relay._asr(transcript(e.COMMAND, True), False))
        with self.assertRaisesRegex(r.Rejected, "asr_order"):
            await self.relay._asr(transcript(e.COMMAND, True), False)
        self.assertEqual(self.relay.metrics["asr_finals"], 1)

    async def test_reject_revisions_replay_and_observer_loss(self):
        await self.receive(FIRST, 28800)
        with self.assertRaisesRegex(r.Rejected, "asr_order"):
            await self.receive(SECOND, 28800)
        with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
            await self.receive(SECOND.replace("left", "right"), 33600)
        self.admit.assert_not_awaited()
        self.admit.return_value = False
        with self.assertRaisesRegex(r.Rejected, "observer"):
            await self.receive(SECOND, 38400)
        self.assertFalse(self.relay._armed)

    async def test_unarmed_commit_cannot_authorize_a_window(self):
        await self.relay._asr(text(r.COMMIT), True)
        with self.assertRaisesRegex(r.Rejected, "asr_order"):
            await self.relay._asr(transcript(e.COMMAND, True), False)
        self.admit.assert_not_awaited()

    async def test_pair_needs_exact_growing_prefixes_and_separate_clip(self):
        for count in ("two", "2"):
            observer = AsyncMock(return_value=True)
            with patch.object(e, "PAIR_SHA", sha256(PCM).hexdigest()):
                self.relay = e.PairRelay(9041, "test-only-private-token", PCM,
                                         verify_tunnel=lambda: True, before_action=observer)
            await self.relay._asr(text(r.UPDATE), True)
            await self.relay._asr(r.Frame(True, r.OP_BINARY, PCM), True)
            first = f"Open {count} new Chrome windows side by side and explain"
            self.assertFalse(await self.receive(FIRST, 24000))
            self.assertFalse(await self.receive(first.replace(count, "too"), 26400))
            self.assertIsNone(await self.receive(first, 28800))
            observer.assert_not_awaited()
            with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
                await self.receive(SECOND, 33600)
            observer.assert_not_awaited()
            self.assertIsNone(await self.receive(first + " how gravity", 38400))
            observer.assert_awaited_once()
            self.assertFalse(await self.receive(first + " how gravity works", 43200))
            await self.relay._asr(text(r.COMMIT), True)
            with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
                await self.relay._asr(transcript(e.COMMAND, True), False)
            final = e.PAIR_COMMAND.replace("two", count, 1)
            self.assertIsNone(await self.relay._asr(transcript(final, True), False))
            observer.assert_awaited_once()
        with self.assertRaisesRegex(r.Rejected, "clip"):
            e.PairRelay(9041, "test-only-private-token", PCM,
                        verify_tunnel=lambda: True, before_action=self.admit)

    def test_prompt_and_clip_scope(self):
        with self.assertRaisesRegex(r.Rejected, "clip"):
            e.EarlyRelay(9041, "test-only-private-token", PCM,
                         verify_tunnel=lambda: True, before_action=self.admit)
        def check(prompt):
            r.validate_chat(json.dumps(body(prompt)).encode(), question=self.relay._question)
        check("explain how gravity works on planet Earth.")
        for prompt in (e.COMMAND, "explain gravity", "open Chrome"):
            with self.assertRaisesRegex(r.Rejected, "chat_scope"):
                check(prompt)


if __name__ == "__main__":
    unittest.main()
