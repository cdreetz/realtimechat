"""Single-use gate for pinned synthetic Chrome placement. Final only by default.

The caller owns the private SSH tunnel, observer and helper. Reuse the
Calculator relay's exact HTTP routes, one-use credentials, chat envelope,
frame checks and cancellation. Do not use with a microphone.
"""
import asyncio
from hashlib import sha256
import re

from chrome_layout_voice import PROMPT, on_topic
import placement_relay as base
from placement_relay import Rejected, message, require

CLIP_SHA = "e0b1761bdfcb417c68f5b11eea9d97a5a62f0afe9fbae4513ebccece9e497fa1"
COMMAND = "Open a new Chrome window on the left and explain gravity."
FINAL = re.compile(r"Open a new Chrome window on the left[,.]? and explain gravity[.!?]?",
                   re.ASCII | re.I)


class Relay(base.Relay):
    @staticmethod
    def _check_clip(pcm):
        require(sha256(pcm).hexdigest() == CLIP_SHA, "clip")

    def __init__(self, port, token, pcm, *, verify_tunnel, before_action):
        require(PROMPT == COMMAND and callable(before_action), "config")
        require(type(pcm) is bytes and 48000 <= len(pcm) <= 6 * 48000
                and len(pcm) % 960 == 0, "clip")
        self._check_clip(pcm)
        super().__init__(port, token, verify_tunnel=verify_tunnel, before_action=before_action)
        self._size = len(pcm)
        self._audio = pcm + bytes(60 * 960)
        self._reply = ""
        self._spoken = ""

    async def _asr(self, frame, sending):
        m = self.metrics
        if sending:
            offset = m["asr_bytes"]
            if frame.opcode == base.OP_BINARY:
                # VAD sends onset and preroll together, then individual
                # frames. The trimmed fixture starts immediately. Neither
                # packet boundaries nor the amount of tail silence is fixed.
                require(frame.data == self._audio[offset:offset + len(frame.data)], "clip")
            elif self._configured:
                require(offset >= self._size, "clip")
            return await super()._asr(frame, True)

        require(frame.opcode == base.OP_TEXT)
        item = message(frame.data)
        base.validate_transcript(item, m["asr_bytes"] // 2)
        require(m["asr_bytes"] and not m["asr_finals"], "asr_order")
        if not item["final"]:
            require(len(item["text"].encode()) <= 512 and m["withheld"] < 64, "asr_limit")
            m["withheld"] += 1
            return False  # Even a perfect partial has no authority.
        require(m["asr_commits"] == 1, "asr_order")
        require(FINAL.fullmatch(item["text"]), "asr_mismatch")
        await self._admit()
        m["asr_finals"] += 1
        # _pump forwards the original frame verbatim.

    async def _admit(self):
        try:
            result = await asyncio.wait_for(self._before(), 1)
            require(result is None or result is True)
        except Exception:
            raise Rejected("observer") from None

    async def _answer(self, source, writer, status, fields):
        # Track only actual assistant deltas, in order, before each write.
        # Retain the original bytes and streaming cadence on the wire.
        stream = _Stream(source, "transfer-encoding" in fields, self)
        await super()._answer(stream, writer, status, fields)
        require(stream.done, "chat_incomplete")

    def _tts(self, frame, sending):
        if sending:
            require(frame.opcode == base.OP_TEXT, "tts_scope")
            phrase = message(frame.data).get("text")
            require(type(phrase) is str and phrase == " ".join(phrase.split()), "tts_scope")
            spoken = (self._spoken + " " + phrase).strip()
            answer = " ".join(self._reply.split())
            require((spoken == answer or answer.startswith(spoken + " "))
                    and re.search(r"\b(?:gravity|gravitational)\b", answer, re.I)
                    and not re.search(r"\b(?:chrome|browser|windows?|preview|opened)\b|://", answer, re.I),
                    "tts_scope")
            super()._tts(frame, True)
            self._spoken = spoken
        else:
            super()._tts(frame, False)


class _Stream:
    """Observe uncompressed SSE without assuming one TCP read per event."""

    def __init__(self, source, chunked, relay):
        self.source = source
        self.chunked = chunked
        self.relay = relay
        self.pending = b""
        self.stopped = self.done = self.eof = False

    async def read(self, limit):
        if self.eof:
            return b""
        if self.chunked:
            header = await self.source.readuntil(b"\r\n")
            require(re.fullmatch(rb"[0-9a-fA-F]{1,8}\r\n", header), "chat_framing")
            size = int(header, 16)
            require(size <= limit, "chat_framing")
            data = await self.source.readexactly(size)
            require(await self.source.readexactly(2) == b"\r\n", "chat_framing")
            self.eof = size == 0
            raw = header + data + b"\r\n"
        else:
            raw = data = await self.source.read(limit)
            self.eof = not data
        lines = (self.pending + data).split(b"\n")
        self.pending = lines.pop()
        require(len(self.pending) < 65536 and (not self.eof or not self.pending), "chat_framing")
        for line in lines:
            line = line.strip()
            if not line or line.startswith(b":"):
                continue
            require(not self.done and line.startswith(b"data:"), "chat_response")
            value = line[5:].strip()
            if value == b"[DONE]":
                require(self.stopped and on_topic(self.relay._reply), "chat_topic")
                self.done = True
            else:
                self._observe(message(value))
        return raw

    def _observe(self, item):
        choices = item.get("choices")
        require(item.get("error") is None and type(choices) is list, "chat_response")
        if not choices and self.stopped and isinstance(item.get("usage"), dict):
            return
        require(not self.stopped and len(choices) == 1 and type(choices[0]) is dict, "chat_response")
        choice = choices[0]
        delta = choice.get("delta")
        require(choice.get("error") is None and choice.get("finish_reason") in (None, "stop")
                and type(delta) is dict and delta.get("role") in (None, "assistant")
                and delta.get("error") is None and delta.get("tool_calls") in (None, [])
                and delta.get("function_call") is None, "chat_response")
        content = delta.get("content")
        require(content is None or type(content) is str, "chat_response")
        self.relay._reply += content or ""
        require(len(self.relay._reply.encode()) <= 8192, "chat_response")
        self.stopped = choice.get("finish_reason") == "stop"
