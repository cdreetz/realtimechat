"""Opt-in gate for two pinned recordings. No standalone listener or launch mode.

The driver owns the tunnel, helper, window observation and shutdown. Call
next_turn() only after checking the first reply, PCM and actual placement.
"""
import asyncio
import re

from chrome_conversation import Observer
from chrome_layout_voice import PREVIEW
from early_chrome_relay import EarlyRelay
import placement_relay as base
from placement_relay import Rejected, require


RIGHT = "Placed Google Chrome on the right."


class Guarded(Observer):
    def __init__(self, port, token, verify, first, follow, before_open, before_move, receipt, *,
                 endpoint=False):
        require(type(receipt) is str and receipt in (RIGHT, PREVIEW)
                and callable(before_open) and callable(before_move)
                and type(first) is bytes and type(follow) is bytes and type(endpoint) is bool, "config")
        super().__init__(port, token, verify, first, follow)
        # Reuse the exact early gate as a state machine, never as a second
        # listener. Only Observer owns the socket, token exchange and PCM.
        self._opening = EarlyRelay(port, token, first, verify_tunnel=verify, before_action=before_open)
        self._before_move = before_move
        self.receipt = receipt
        self._moved = False
        self._endpoint = endpoint
        self._matches = 0
        self._literal = None

    def _check_link(self):
        try:
            verified = self._verify()
            require(verified is None or verified is True)
        except Exception:
            raise Rejected("tunnel") from None
        require(not self.failed.is_set(), "tunnel")

    def next_turn(self):
        first = self.voices[0]
        require(self._opening._armed and self._opening.metrics["asr_finals"] == 1
                and first.done == len(first.parts) > 0
                and " ".join(first.parts) == " ".join(self._reply.split()), "turn_order")
        self._check_link()
        super().next_turn()

    async def _admit_motion(self):
        require(not self._moved and self.metrics["chat_requests"] == 1 and self.stream_done, "asr_order")
        try:
            result = await asyncio.wait_for(self._before_move(), 1)
            require(result is None or result is True)
        except Exception:
            raise Rejected("observer") from None
        self._check_link()
        self._moved = True

    async def _endpoint_update(self, seg, item):
        # Test-only mode. Pass a clean prefix or the exact fixed command,
        # never an arbitrary interim transcript. The third match must cover
        # the whole pinned fixture. Recheck the window before forwarding it.
        count, text = item["decoded_samples"], item["text"]
        require(type(count) is int and seg.decoded < count <= seg.sent // 2
                and seg.partials < 64, "progress")
        if self._matches == 0 and re.fullmatch(r"Move(?: it)?[.]?", text, re.I | re.ASCII):
            return False
        require(re.fullmatch(r"Move it right\.?", text, re.I | re.ASCII)
                and (self._literal is None or self._literal == text), "asr_mismatch")
        self._literal = text
        if seg.commit is not None:
            return True
        if self._matches == 2:
            require(len(seg.offsets) == 1 and seg.offsets[0] + count * 2 >= seg.end, "pcm_incomplete")
            await self._admit_motion()
            require(seg.commit is None, "late_move")
        self._matches += 1
        return False

    async def _asr(self, frame, sending):
        if sending:
            return await super()._asr(frame, True)
        require(frame.opcode == base.OP_TEXT)
        item = base.message(frame.data)
        seg, m = self.segments[self.index], self.metrics
        require(type(item.get("segment")) is int and item["segment"] == self.index + 1
                and seg.sent and m["asr_finals"] == self.index, "asr_order")
        base.validate_transcript(dict(item, segment=1), seg.sent // 2)
        require(len(item["text"].encode()) <= 512, "asr_limit")
        if not self.index:
            gate = self._opening
            gate.metrics.update(asr_bytes=seg.sent, asr_commits=m["asr_commits"])
            armed = gate._armed
            withheld = await gate._asr(frame, False) is False
            if not armed and gate._armed:
                require(seg.commit is None, "late_open")
                self._check_link()
        else:
            withheld = not item["final"]
            if withheld and self._endpoint:
                withheld = await self._endpoint_update(seg, item)
            elif not withheld:
                require(seg.commit is not None and m["asr_commits"] == 2
                        and m["chat_requests"] == 1 and self.stream_done, "asr_order")
                require(re.fullmatch(r"Move it right\.?", item["text"], re.I | re.ASCII), "asr_mismatch")
                if self._endpoint:
                    require(self._moved and self._matches >= 3, "no_endpoint")
                else:
                    await self._admit_motion()
        if withheld:
            # Retain the segment-relative cursor check even on a suppressed
            # hypothesis. No changes to content or synthesis of input.
            seg.observe(item["text"], item.get("decoded_samples"))
            m["withheld"] += 1
            return False
        # Only a successful callback can permit the final counter to
        # advance and the inherited HTTP gate to admit a planner request.
        return await super()._asr(frame, False)

    def _tts(self, frame, sending):
        if not self.index:
            if sending:
                require(re.search(r"\b(?:gravity|gravitational)\b", self._reply, re.I)
                        and not re.search(r"\b(?:chrome|browser|windows?|preview|opened)\b|://",
                                          self._reply, re.I), "tts_scope")
            return super()._tts(frame, sending)
        require(self._moved and self.metrics["asr_finals"] == 2 and self.stream_done
                and self.metrics["tts_connections"] == 1
                and self._tts_pumps.get(asyncio.current_task()) == 1, "stale_voice")
        voice = self.voices[1]
        if sending:
            require(frame.opcode == base.OP_TEXT, "tts_scope")
            phrase = base.message(frame.data).get("text")
            # Preview has two sentences. A native placement has just one.
            sequence = (*voice.parts, phrase)
            require(sequence == (self.receipt,) or (
                self.receipt == PREVIEW and sequence in (
                    ("Preview only.",), ("Preview only.", "No desktop changes."))), "tts_scope")
        # Retain exact frame validation, one outstanding phrase, ordered
        # nonempty PCM, byte limits and the per-turn digest for the driver.
        base.Relay._tts(self, frame, sending)
        voice.observe(frame, sending)
