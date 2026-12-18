"""Offline checks. All sockets, tokens, transcripts and frames are synthetic."""
import asyncio
from io import BytesIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import placement_relay as r


def text(event):
    return r.Frame(True, r.OP_TEXT, json.dumps(event).encode())


def transcript(value, final=False):
    return text(dict(type="transcript", segment=1, text=value, final=final))


def reader(raw):
    source = asyncio.StreamReader()
    source.feed_data(raw)
    source.feed_eof()
    return source


def framed(*frames):
    data = BytesIO()
    for frame in frames:
        frame.write(data.write, mask=False)
    return data.getvalue()


class Writer:
    def __init__(self):
        self.data = bytearray()
        self.closed = False

    def write(self, block):
        self.data.extend(block)

    async def drain(self):
        pass

    def close(self):
        self.closed = True


def body(question="explain gravity"):
    return dict(model="qwen", stream=True, max_completion_tokens=768, messages=[
        dict(role="system", content=r.SYSTEM), dict(role="user", content=question)])


class Scope(unittest.TestCase):
    def test_only_literal_single_command_prefixes(self):
        for value in ("", "Op", "OPEN.", "open Calculator,", "Open Calculator and move",
                      "Open Calculator and move it left!", "Open calculator and move it left and...",
                      r.COMMAND + "?"):
            self.assertTrue(r.allowed(value, False))
        for value in ("Open", "Open Calculator.", r.COMMAND + ",", ""):
            self.assertFalse(r.allowed(value, True))
        for value in (None, True, 1, " ", ".", " Open", "Open ", "Open  Calculator",
                      "Open Calculator. And", "Open Calculatör", "Open Calculatоr",
                      "Open Terminal", "Open Calculator and stop", "Open Calculator\n",
                      r.COMMAND + "!!", r.COMMAND + ". Open Notes", r.COMMAND + "\u200d"):
            for final in (False, True):
                self.assertFalse(r.allowed(value, final))
        for suffix in ("", ".", "!", "?"):
            self.assertTrue(r.allowed(r.COMMAND.upper() + suffix, True))

    def test_one_tool_free_question(self):
        r.validate_chat(json.dumps(body("Explain gravity?")).encode())
        history = body()
        history["messages"].insert(1, dict(role="assistant", content="prior"))
        other_system = body()
        other_system["messages"][0]["content"] += " More tools."
        for item in (body(r.COMMAND), body("explain gravity and move it right"), history,
                     other_system, dict(body(), tools=[]), dict(body(), model="other"),
                     dict(body(), stream=False), dict(body(), max_completion_tokens=768.0)):
            with self.assertRaises(r.Rejected):
                r.validate_chat(json.dumps(item).encode())
        with self.assertRaises(r.Rejected):
            r.message(b'{"text":"x","text":"Open"}')


class RelayTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.observer = AsyncMock(return_value=None)
        self.verify = Mock(return_value=None)
        self.relay = r.Relay(9041, "test-only-server-token", verify_tunnel=self.verify,
                             before_action=self.observer)
        self.relay._server = Mock()
        self.relay._host = "127.0.0.1:12345"

    async def start_audio(self):
        await self.relay._asr(text(r.UPDATE), True)
        await self.relay._asr(r.Frame(True, r.OP_BINARY, bytes(960)), True)

    async def test_callbacks_before_unmodified_frames(self):
        await self.start_audio()
        await self.relay._asr(text(r.COMMIT), True)
        a = transcript("Open Calculator,")
        b = transcript(r.COMMAND.lower() + ".", True)
        out = Writer()
        observations = []

        async def check():
            observations.append(bytes(out.data))

        self.observer.side_effect = check
        data = framed(a, b)
        with self.assertRaises(asyncio.IncompleteReadError):
            await self.relay._pump(reader(data), out, False, True)
        self.assertEqual(observations, [b"", framed(a)])
        self.assertEqual(out.data, data)
        self.assertEqual(self.relay.metrics["asr_finals"], 1)
        with self.assertRaises(r.Rejected):
            await self.relay._asr(b, False)
        with self.assertRaises(r.Rejected):
            await self.relay._asr(text(r.COMMIT), True)

    async def test_fixed_landmarks_distinguish_an_ambiguous_boundary(self):
        await self.start_audio()
        for tail in ("", "...", " x.", " explain"):
            await self.relay._asr(transcript("Open Calculator and move it left and" + tail), False)
        self.assertEqual([entry[1:3] for entry in self.relay.evidence],
                         [["and", "sent"], ["dangling", "sent"], ["suffix", "held"], ["topic", "sent"]])
        self.assertNotIn("Calculator", repr(self.relay.evidence))

    async def test_progress_preserves_wire_bytes_and_command_restrictions(self):
        await self.start_audio()
        partial = dict(type="transcript", text="Open Calculator", segment=1,
                       final=False, decoded_samples=480)
        out = Writer()
        with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
            await self.relay._asr(text(dict(partial, text="Open Terminal")), False)
        held = text(dict(partial, text="Open Cali.", decoded_samples=240))
        data = framed(transcript("Open"), held, text(partial))
        with self.assertRaises(asyncio.IncompleteReadError):
            await self.relay._pump(reader(data), out, False, True)
        self.assertEqual(bytes(out.data), framed(transcript("Open"), text(partial)))
        self.assertEqual(self.relay.progress, [[None, 480, 480], [240, 480, 480], [480, 480, 480]])
        self.assertEqual(self.relay.metrics["withheld"], 1)
        self.assertEqual(self.observer.await_count, 2)

    async def test_progress_cannot_claim_future_audio_or_change_the_final(self):
        await self.start_audio()
        partial = dict(type="transcript", text="Open", segment=1, final=False)
        for samples in (None, False, True, -1, 0, 481, 2**63, "480", 480.0):
            with self.assertRaisesRegex(r.Rejected, "shape"):
                await self.relay._asr(text(dict(partial, decoded_samples=samples)), False)
        with self.assertRaisesRegex(r.Rejected, "shape"):
            await self.relay._asr(text(dict(partial, decoded_samples=1, extra=True)), False)
        await self.relay._asr(text(r.COMMIT), True)
        with self.assertRaisesRegex(r.Rejected, "shape"):
            await self.relay._asr(text(dict(partial, text=r.COMMAND, final=True, decoded_samples=480)), False)
        self.observer.assert_not_awaited()

    async def test_no_data_without_grant_and_commit(self):
        with self.assertRaises(r.Rejected):
            await self.relay._asr(transcript("Open"), False)
        await self.start_audio()
        for event in (transcript(r.COMMAND, True), transcript("Open Notes"),
                      text(dict(type="transcript", text="Open", segment=True, final=False)),
                      text(dict(type="transcript", text="Open", segment=2, final=False)),
                      text(dict(type="transcript", text="Open", segment=1, final=False, extra=1))):
            with self.assertRaises(r.Rejected):
                await self.relay._asr(event, False)
        self.observer.assert_not_awaited()

    async def test_withheld_fragments_never_reach_helper_or_pass_as_final(self):
        await self.start_audio()
        good = transcript("Open Calculator.")
        cases = ["Open Cali.", "Open Calculation", "Open can.", "Open calculator and loo.",
                 "Open calculator and view.",
                 "Open calculator and move it left and explain graph."]
        guesses = [transcript(value) for value in cases]
        out = Writer()
        with self.assertRaises(asyncio.IncompleteReadError):
            await self.relay._pump(reader(framed(*guesses, good)), out, False, True)
        self.assertEqual(out.data, framed(good))
        self.assertEqual(self.relay.metrics["withheld"], len(guesses))
        self.assertEqual([entry[1:3] for entry in self.relay.evidence],
                         [["other", "held"], ["other", "held"], ["other", "held"],
                          ["app", "held"], ["app", "held"],
                          ["topic", "held"], ["app", "sent"]])
        self.assertNotIn("graph", repr(self.relay.evidence))
        self.assertEqual(self.observer.await_count, 1)
        with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
            await self.relay._asr(transcript("Open Cali and stop."), False)
        await self.relay._asr(text(r.COMMIT), True)
        for value in cases:
            with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
                await self.relay._asr(transcript(value, True), False)

    async def test_mismatch_and_observer_both_block_the_entire_bad_frame(self):
        await self.start_audio()
        out = Writer()
        for value, error in (("Open Terminal", "asr_mismatch"), ("Open Calculator", "observer")):
            self.observer.side_effect = RuntimeError("fixture data")
            with self.assertRaisesRegex(r.Rejected, "^" + error + "$"):
                await self.relay._pump(reader(framed(transcript(value))), out, False, True)
            self.assertFalse(out.data)
        self.observer.assert_awaited_once_with()

    async def test_unfiltered_preview_cannot_be_combined_with_live_guard(self):
        opts = dict(verify_tunnel=self.verify, preview=True)
        with self.assertRaises(r.Rejected):
            r.Relay(9041, "test-only-server-token", before_action=self.observer, **opts)
        self.relay = r.Relay(9041, "test-only-server-token", **opts)
        await self.start_audio()
        source = framed(transcript("Open Cali."), transcript("Open calculator and view."))
        out = Writer()
        with self.assertRaises(asyncio.IncompleteReadError):
            await self.relay._pump(reader(source), out, False, True)
        self.assertEqual(out.data, source)
        self.assertEqual(self.relay.metrics["withheld"], 0)
        await self.relay._asr(text(r.COMMIT), True)
        with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
            await self.relay._asr(transcript("Open Cali.", True), False)

    async def test_changed_app_or_additional_action_aborts_live_trial(self):
        await self.start_audio()
        for fragment in ("Open Calendar.", "Open calculator and move it left and back.",
                         "Open calculator and move it right.", "Open calculator and stop."):
            with self.assertRaisesRegex(r.Rejected, "asr_mismatch"):
                await self.relay._asr(transcript(fragment), False)
        self.observer.assert_not_awaited()

    def post(self, extra=""):
        data = json.dumps(body()).encode()
        return reader((f"POST {r.CHAT} HTTP/1.1\r\nHost: {self.relay._host}\r\n"
                       f"Authorization: Bearer {self.relay._key}\r\n{extra}"
                       f"Content-Type: application/json\r\nContent-Length: {len(data)}\r\n\r\n").encode() + data)

    async def test_reject_before_final_and_untrusted_headers(self):
        with patch.object(asyncio, "open_connection", new_callable=AsyncMock) as dial:
            with self.assertRaisesRegex(r.Rejected, "chat_order"):
                await self.relay._route(self.post(), Writer())
            self.relay.metrics["asr_finals"] = 1
            for extra in ("Origin: http://untrusted\r\n", "Authorization: Bearer again\r\n",
                          "Transfer-Encoding: chunked\r\n", "Content-Length: 0\r\n"):
                with self.assertRaises(r.Rejected):
                    await self.relay._route(self.post(extra), Writer())
            dial.assert_not_awaited()

    async def test_tunnel_refusal_writes_no_credentials_and_latches(self):
        dest = Writer()
        self.relay.metrics["asr_finals"] = 1
        self.verify.side_effect = RuntimeError("fixture data")
        with patch.object(asyncio, "open_connection", return_value=(reader(b""), dest)):
            await self.relay._serve(self.post(), Writer())
        self.assertTrue(dest.closed and not dest.data)
        self.assertTrue(self.relay.failed.is_set())
        self.assertEqual(self.relay.reason, "tunnel")
        self.assertEqual(self.relay.metrics["chat_requests"], 0)
        self.relay._server.close.assert_called_once()

    async def test_upgrade_uses_new_key_and_blocks_coalesced_unsolicited_text(self):
        challenge = "dGhlIHNhbXBsZSBub25jZQ=="
        client = asyncio.StreamReader()
        client.feed_data((f"GET {r.ASR} HTTP/1.1\r\nHost: {self.relay._host}\r\n"
                          f"Authorization: Bearer {self.relay._key}\r\nConnection: Upgrade\r\n"
                          f"Upgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
                          f"Sec-WebSocket-Key: {challenge}\r\n\r\n").encode())
        handshake = ("HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\n"
                     f"Upgrade: websocket\r\nSec-WebSocket-Accept: {r.accept_key(challenge)}\r\n\r\n")
        upstream = reader(handshake.encode() + framed(transcript("Open Calculator")))
        dest, out = Writer(), Writer()
        with patch.object(asyncio, "open_connection", return_value=(upstream, dest)):
            await self.relay._serve(client, out)
        self.verify.assert_called_once_with()
        self.assertIn(b"Authorization: Bearer test-only-server-token\r\n", dest.data)
        self.assertNotIn(self.relay._key.encode(), dest.data)
        self.assertEqual(out.data.partition(b"\r\n\r\n")[2], b"")
        self.assertTrue(out.closed and dest.closed and self.relay.failed.is_set())
        self.assertEqual(self.relay.reason, "asr_order")
        self.observer.assert_not_awaited()

    async def test_one_pinned_http_stream_no_extra_headers(self):
        self.relay.metrics["asr_finals"] = 1
        data = b"data: [DONE]\n\n"
        upstream = reader(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                          b"X-Private: ignored\r\nConnection: close\r\n\r\n" + data)
        dest, out = Writer(), Writer()
        with patch.object(asyncio, "open_connection", return_value=(upstream, dest)) as dial:
            await self.relay._route(self.post("X-Private: ignored\r\n"), out)
            with self.assertRaisesRegex(r.Rejected, "chat_order"):
                await self.relay._route(self.post(), out)
            dial.assert_awaited_once_with("127.0.0.1", 9041)
        self.verify.assert_called_once_with()
        self.assertIn(b"Authorization: Bearer test-only-server-token\r\n", dest.data)
        self.assertNotIn(self.relay._key.encode(), dest.data)
        self.assertNotIn(b"ignored", dest.data + out.data)
        self.assertTrue(out.data.endswith(data))
        self.assertEqual(self.relay.metrics["chat_requests"], 1)

    async def test_tts_needs_a_planner_request_and_ordered_pcm(self):
        speak = text(dict(type="speak", text="Gravity attracts masses."))
        done = text(dict(type="done"))
        with self.assertRaises(r.Rejected):
            self.relay._tts(speak, True)
        self.relay.metrics["chat_requests"] = 1
        self.relay._tts(speak, True)
        with self.assertRaises(r.Rejected):
            self.relay._tts(speak, True)
        with self.assertRaises(r.Rejected):
            self.relay._tts(done, False)
        self.relay._tts(r.Frame(True, r.OP_BINARY, bytes(960)), False)
        self.relay._tts(done, False)
        self.assertEqual(self.relay.metrics["tts_done"], 1)


if __name__ == "__main__":
    unittest.main()
