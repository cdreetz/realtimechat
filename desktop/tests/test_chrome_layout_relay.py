"""Offline-only Chrome gate checks. No real clip, helper, credentials or sockets."""
import asyncio
from hashlib import sha256
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_layout_relay as c
import placement_relay as r
from test_placement_relay import Writer, body, framed, reader, text, transcript

PCM = b"".join(bytes([i + 1]) * 960 for i in range(100))
TOKEN = "synthetic-gateway-credential"
FIRST = "Gravity pulls objects with mass toward each other."
LAST = " It keeps Earth in orbit."
STATUS = "HTTP/1.1 200 OK"
SSE = {"content-type": "text/event-stream"}


def audio(data):
    return r.Frame(True, r.OP_BINARY, data)


def event(content, stop=False, **extra):
    choice = dict(delta=dict(content=content, **extra), finish_reason="stop" if stop else None)
    return b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n"


def speak(phrase):
    return text(dict(type="speak", text=phrase))


class Gate(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.guard = AsyncMock(return_value=None)
        self.kw = dict(verify_tunnel=lambda: True, before_action=self.guard)
        with patch.object(c, "CLIP_SHA", sha256(PCM).hexdigest()):
            self.gate = c.Relay(9041, TOKEN, PCM, **self.kw)

    async def commit(self):
        await self.gate._asr(text(r.UPDATE), True)
        for chunk in (PCM[:960 * 5], PCM[960 * 5:], bytes(960 * 19)):
            await self.gate._asr(audio(chunk), True)
        await self.gate._asr(text(r.COMMIT), True)

    def test_pinned_only(self):
        self.assertEqual(c.CLIP_SHA, "e0b1761bdfcb417c68f5b11eea9d97a5a62f0afe9fbae4513ebccece9e497fa1")
        with self.assertRaisesRegex(r.Rejected, "clip"):
            c.Relay(9041, TOKEN, PCM, **self.kw)
        with self.assertRaisesRegex(r.Rejected, "config"):
            c.Relay(9041, TOKEN, PCM, before_action=None, verify_tunnel=lambda: True)

    async def test_cannot_substitute_preroll_truncate_or_append_speech(self):
        await self.gate._asr(text(r.UPDATE), True)
        for data in (bytes(960), PCM[960:1920], PCM[:-1] + b"\0"):
            with self.assertRaisesRegex(r.Rejected, "clip"):
                await self.gate._asr(audio(data), True)
        await self.gate._asr(audio(PCM[:-960]), True)
        with self.assertRaisesRegex(r.Rejected, "clip"):
            await self.gate._asr(text(r.COMMIT), True)
        await self.gate._asr(audio(PCM[-960:]), True)
        for data in (PCM[:960], bytes(61 * 960)):
            with self.assertRaisesRegex(r.Rejected, "clip"):
                await self.gate._asr(audio(data), True)
        with self.assertRaisesRegex(r.Rejected, "asr_order"):
            await self.gate._asr(transcript(c.COMMAND, True), False)
        self.guard.assert_not_awaited()

    async def test_exact_single_final_unchanged_after_observer(self):
        await self.commit()
        final = transcript(c.COMMAND.upper(), True)
        out = Writer()

        async def verify():
            self.assertFalse(out.data)

        self.guard.side_effect = verify
        wire = framed(transcript("Open Terminal"), transcript(c.COMMAND), final)
        with self.assertRaises(asyncio.IncompleteReadError):
            await self.gate._pump(reader(wire), out, False, True)
        self.assertEqual(out.data, framed(final))
        self.guard.assert_awaited_once_with()
        self.assertEqual(self.gate.metrics["withheld"], 2)
        self.assertEqual(self.gate.metrics["asr_partials"], 0)
        self.assertEqual(self.gate.metrics["asr_finals"], 1)
        for replay in (final, transcript("Open")):
            with self.assertRaisesRegex(r.Rejected, "asr_order"):
                await self.gate._asr(replay, False)

    async def test_invalid_progress_final_or_guard_never_reaches_helper(self):
        await self.commit()
        out = Writer()
        for value in ("Open Chrome.", r.COMMAND, c.COMMAND + " Move it right.", c.COMMAND + "\n",
                      c.COMMAND.replace("left", "right"), c.COMMAND.replace("Chrome", "Chrοme"),
                      c.COMMAND.replace("new ", ""), c.COMMAND.replace("gravity", "my desktop")):
            with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
                await self.gate._pump(reader(framed(transcript(value, True))), out, False, True)
        for value in (True, 2**32):
            invalid = text(dict(type="transcript", segment=1, text=c.COMMAND,
                                final=False, decoded_samples=value))
            with self.assertRaisesRegex(r.Rejected, "shape"):
                await self.gate._pump(reader(framed(invalid)), out, False, True)
        self.guard.assert_not_awaited()
        self.guard.side_effect = RuntimeError("synthetic observer detail")
        with self.assertRaisesRegex(r.Rejected, "^observer$"):
            await self.gate._pump(reader(framed(transcript(c.COMMAND, True))), out, False, True)
        self.assertEqual(self.gate.metrics["asr_finals"], 0)
        self.assertFalse(out.data)

    async def test_only_independent_gravity_request_after_final(self):
        def post(question):
            data = json.dumps(body(question)).encode()
            return reader((f"POST {r.CHAT} HTTP/1.1\r\nHost: {self.gate._host}\r\n"
                           f"Authorization: Bearer {self.gate._key}\r\n"
                           f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n"
                           ).encode() + data)

        self.gate._host = "127.0.0.1:12345"
        await self.commit()
        with patch.object(asyncio, "open_connection", new_callable=AsyncMock) as dial:
            with self.assertRaisesRegex(r.Rejected, "chat_order"):
                await self.gate._route(post("explain gravity"), Writer())
            await self.gate._asr(transcript(c.COMMAND, True), False)
            with self.assertRaisesRegex(r.Rejected, "chat_scope"):
                await self.gate._route(post(c.COMMAND), Writer())
            dial.assert_not_awaited()

    async def test_only_ordered_real_answer_phrases_over_split_http_chunks(self):
        self.gate.metrics["chat_requests"] = 1
        data = event(FIRST) + event(LAST, stop=True) + b"data: [DONE]\n\n"
        raw = b"".join(b"%x\r\n" % len(part) + part + b"\r\n" for part in
                       (data[:7], data[7:83], data[83:])) + b"0\r\n\r\n"
        out = Writer()
        await self.gate._answer(reader(raw), out, STATUS, dict(SSE, **{"transfer-encoding": "chunked"}))
        self.assertEqual(out.data.partition(b"\r\n\r\n")[2], raw)
        for bad in (c.COMMAND, LAST.strip(), "Gravity opens Chrome.", FIRST + " Extra."):
            with self.assertRaisesRegex(r.Rejected, "tts_scope"):
                self.gate._tts(speak(bad), True)
        self.gate._tts(speak(FIRST), True)
        self.gate._tts(audio(bytes(960)), False)
        self.gate._tts(text({"type": "done"}), False)
        with self.assertRaisesRegex(r.Rejected, "tts_scope"):
            self.gate._tts(speak(FIRST), True)
        self.gate._tts(speak(LAST.strip()), True)
        self.assertEqual(self.gate.metrics["tts_speaks"], 2)

    async def test_unrelated_response_tool_and_truncation_fail(self):
        for raw in (event("Open Chrome.", stop=True) + b"data: [DONE]\n\n",
                    event(FIRST, tool_calls=[{}]), event(FIRST, stop=True)):
            with self.assertRaises(r.Rejected):
                await self.gate._answer(reader(raw), Writer(), STATUS, SSE)


if __name__ == "__main__":
    unittest.main()
