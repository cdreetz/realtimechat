"""No model, signal generator, helper, network or desktop required."""
import asyncio
import json
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import pace_context as pace
import pace_context_relay as proxy


def packet(body):
    return SimpleNamespace(fin=True, opcode=proxy.OP_TEXT, data=json.dumps(body).encode())


def event(action, status, early, key=1):
    return dict(id=key, status=status, action=action, early=early, detail=pace.PREVIEW)


class PolicyTests(unittest.TestCase):
    def test_wrong_model_pid_arms_port_or_helper_mode(self):
        base = {b"RT_GATEWAY_PORT": b"9042"}
        wide = {**base, b"RT_ASR_PARTIAL_CONTEXT": b"wide"}
        proxy.verify_settings(base, 9042, False, pace.mid.MODEL)
        proxy.verify_settings(wide, 9042, True, pace.mid.MODEL)
        for config, port, arm, model in ((wide, 9042, False, pace.mid.MODEL), (base, 9042, True, pace.mid.MODEL),
                                         (base, 9043, False, pace.mid.MODEL), (wide, 9042, True, "0" * 64)):
            with self.assertRaises(ValueError):
                proxy.verify_settings(config, port, arm, model)
        ready = dict(type="ready", model=proxy.MODEL, remote=True, agent=True, voice=True,
                     local_asr=False, live=False, server_tasks=False)
        pace.ready(ready)
        for k, v in (("model", "other"), ("live", True), ("local_asr", True), ("server_tasks", True)):
            with self.assertRaises(ValueError):
                pace.ready(dict(ready, **{k: v}))

    def test_reject_wrong_asr_and_duplicate_commit(self):
        relay = proxy.Relay(9042, "x" * 32)
        update = packet(proxy.UPDATE)
        with self.assertRaises(ValueError):
            relay.observe(SimpleNamespace(fin=True, opcode=proxy.OP_TEXT,
                                          data=update.data.replace(b'"asr"', b'"other"')), True, 0)
        relay.observe(update, True, 0)
        relay.observe(SimpleNamespace(fin=True, opcode=proxy.OP_BINARY, data=bytes(960)), True, 1)
        final = packet(dict(type="transcript", text="synthetic", final=True, segment=1))
        with self.assertRaises(ValueError):
            relay.observe(final, False, 1)
        relay.observe(packet(proxy.COMMIT), True, 2)
        with self.assertRaises(ValueError):
            relay.observe(packet(proxy.COMMIT), True, 3)
        relay.observe(final, False, 3)
        with self.assertRaises(ValueError):
            relay.observe(final, False, 4)

    def test_exact_order_and_matching_preview_completion(self):
        trace = pace.Trace(0, pace.mid.EXPECTED)
        trace.hearing = 20
        first = {"kind": "open_app", "app": "calculator"}
        second = {"kind": "open_app", "app": "editor"}
        text = "Synthetic calculator and"
        trace.transcript(dict(text=text, final=False), 700)
        trace.action(event(first, "running", True), 705)
        trace.action(event(first, "done", True), 710)
        trace.transcript(dict(text=text + " the editor on the left.", final=True), 1500)
        for key, payload in enumerate((second, dict(kind="snap_window", app="editor", layout="left")), 2):
            trace.action(event(payload, "running", False, key), 1500 + 10 * key)
            trace.action(event(payload, "done", False, key), 1501 + 10 * key)
        wire = SimpleNamespace(pcm=bytes(960), first_pcm=10.04, partials=[(10.69, text), (11.3, "late")],
                               commit=11.25, final=(11.49, "synthetic"), planner_calls=0)
        result = trace.result(wire, 10, bytes(960))
        self.assertTrue(result["early_done"] and result["exact_actions"] and result["complete"])
        self.assertEqual(result["partial_to_dispatch_ms"], 5)
        self.assertEqual(result["before_final_ms"], 790)
        self.assertEqual(result["commit_to_final_ms"], 250)
        self.assertEqual(result["undelivered_partials"], 1)
        self.assertNotIn("synthetic", json.dumps(result).lower())
        self.assertFalse(pace.pair(0, result, result)["reject"])
        for changed in (dict(complete=False), dict(exact_actions=False), dict(early_done=False),
                        dict(gated_sha256="other"), dict(unsafe_early=True), dict(final_cue=False)):
            self.assertTrue(pace.pair(0, result, dict(result, **changed))["reject"])

    def test_changed_metadata_and_duplicate_ids_rejected(self):
        for change in (dict(id=99), dict(early=False), dict(detail="other"), dict(action={"kind": "other"})):
            trace = pace.Trace(6, [])
            trace.action(event({}, "running", True), 100)
            with self.assertRaises(ValueError):
                trace.action(dict(event({}, "done", True), **change), 101)
        trace = pace.Trace(6, [])
        trace.action(event({}, "running", True), 100)
        trace.action(event({}, "cancelled", True), 101)
        with self.assertRaises(ValueError):
            trace.action(event({}, "running", True), 102)

    def test_corrections_are_ordered_after_the_cue(self):
        self.assertTrue(pace.cues(7, "actually maximize"))
        self.assertFalse(pace.cues(7, "maximize actually"))
        self.assertFalse(pace.cues(12, "left actually put notes on the right"))
        self.assertTrue(pace.cues(12, "right actually put notes on the left"))
        self.assertFalse(pace.cues(11, "Never mind."))
        self.assertFalse(pace.cues(6, "Launch calculator"))


class IsolationTests(unittest.IsolatedAsyncioTestCase):
    async def request(self, method, path, valid=True):
        relay = proxy.Relay(9042, "secret" * 6)
        body = json.dumps(dict(model=proxy.MODEL, stream=True)).encode()
        request = (f"{method} {path} HTTP/1.1\r\nAuthorization: Bearer {relay.key if valid else 'invalid'}\r\n"
                   f"Upgrade: websocket\r\nContent-Length: {len(body)}\r\n\r\n").encode()
        reader = asyncio.StreamReader()
        reader.feed_data(request + body)
        reader.feed_eof()
        writes = []
        writer = SimpleNamespace(close=lambda: None, drain=AsyncMock(), write=writes.append)
        with patch.object(asyncio, "open_connection", new_callable=AsyncMock) as connect:
            await relay.serve(reader, writer)
            connect.assert_not_called()
        return relay, writes

    async def test_no_external_planner_tts_or_unknown_route(self):
        relay, writes = await self.request("POST", "/v1/chat/completions")
        self.assertFalse(relay.rejected)
        self.assertEqual(writes, [proxy.SSE])
        for method, path, valid in (("GET", "/v1/realtime?model=voice", True),
                                    ("GET", proxy.ASR, False), ("POST", "/v1/tasks", True)):
            relay, writes = await self.request(method, path, valid)
            self.assertTrue(relay.rejected)
            self.assertEqual(writes, [])

    async def test_spoken_stop_is_recorded_without_restarting(self):
        words = "Never mind."
        packets = [dict(type="state", state="hearing"), dict(type="transcript", text=words, final=False),
                   dict(type="mic", enabled=False, reason="spoken_stop"), dict(type="clear_audio"),
                   dict(type="state", state="idle")]
        ws = SimpleNamespace(send=AsyncMock(), recv=AsyncMock(side_effect=list(map(json.dumps, packets))))
        relay = SimpleNamespace(pcm=bytes(960), first_pcm=None, partials=[(1, words)],
                                commit=None, final=None, planner_calls=0)
        result = await pace.measure(ws, relay, (11, bytes(960), [], "", None))
        self.assertIsNotNone(result["unexpected_stop_ms"])
        self.assertFalse(result["complete"])
        self.assertTrue(all(isinstance(call.args[0], bytes) for call in ws.send.await_args_list))


if __name__ == "__main__":
    unittest.main()
