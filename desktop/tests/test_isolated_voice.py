"""Offline wire-level tests for the supplemental synthetic probe."""
from contextlib import asynccontextmanager
import json
import unittest
from unittest.mock import AsyncMock, patch

import isolated_voice as iso


class ObservationTests(unittest.TestCase):
    def setUp(self):
        binding = patch.object(iso.held, "CASES", iso.PROFILE)
        binding.start()
        self.addCleanup(binding.stop)

    def start(self, number):
        self.probe = iso.Observation(number, [iso.cv.SILENCE])
        self.probe.trial.started = 1
        self.probe.trial.sent = 1
        self.emit("clear_audio")
        self.emit("state", state="hearing")

    def emit(self, kind, **fields):
        self.probe.update(json.dumps(dict(type=kind, **fields)))

    def action(self, identity, action, *, early=False, cancelled=False):
        fields = dict(id=identity, action=action, early=early)
        self.emit("action", status="running", **fields)
        self.emit("action", status="cancelled" if cancelled else "done",
                  detail="Preview only. No desktop changes.", **fields)

    def finish(self):
        self.emit("metric", label="First token")
        self.emit("reply", text="Preview only. No desktop changes.", final=True)
        self.emit("state", state="listening")
        return self.probe.result()

    def test_same_partial_is_a_false_stop_only_for_the_negative(self):
        for n in (11, 13):
            self.start(n)
            self.emit("transcript", text="Never mind.", final=False)
            self.emit("mic", enabled=False, reason="spoken_stop", phrase="never mind")
            self.assertFalse(self.probe.result()["hit"])
            self.emit("clear_audio")
            self.assertFalse(self.probe.result()["hit"])
            self.emit("state", state="idle")
            row = self.probe.result()
            self.assertEqual(row["hit"], n == 13)
            self.assertEqual(row["false_stop"], n == 11)
            self.assertEqual(row["matched_stop"], "never mind")
            self.assertTrue(row["reason_confirmed"])
            self.assertFalse(row["final"])

    def test_mic_loss_mismatched_reason_and_rearm_are_not_spoken_stop_success(self):
        self.start(13)
        with self.assertRaises(iso.cv.Check):
            self.emit("mic", enabled=False)
        self.start(13)
        self.emit("transcript", text="Never mind.", final=True)
        with self.assertRaises(iso.cv.Check):
            self.emit("mic", enabled=False, reason="spoken_stop", phrase="cancel")
        self.start(14)
        self.emit("transcript", text="Stop!", final=True)
        self.emit("mic", enabled=False)
        with self.assertRaises(iso.cv.Check):
            self.emit("mic", enabled=True)

    def test_twelve_requires_both_completed_previews_and_correct_order(self):
        for before, cancelled in ((False, False), (False, True), (True, False)):
            self.start(12)
            self.emit("transcript", text="Open Notes on the right", final=False)
            if cancelled:
                self.action(1, dict(kind="snap_window", app="notes", layout="right"),
                            early=True, cancelled=True)
            self.action(2, dict(kind="open_app", app="notes"), early=True)
            if not before:
                self.probe.trial.correction = 2
            self.emit("transcript", text="Open Notes on the right, actually put Notes on the left instead.",
                      final=True)
            self.action(3, dict(kind="snap_window", app="notes", layout="left"))
            row = self.finish()
            self.assertEqual(row["hit"], not (before or cancelled))
            self.assertEqual(row["unexpected_action"], before or cancelled)
            self.assertEqual(len(row["cancelled"]), int(cancelled))
            self.assertEqual(row["completed"], ["open_app.notes", "snap_window.notes.left"])

    def test_negative_needs_ordered_cues_and_no_dispatch(self):
        for dispatch, text in ((False, "Never move the editor window"), (False, "Move the editor"),
                               (True, "Never move the editor window")):
            self.start(11)
            self.emit("transcript", text=text, final=True)
            if dispatch:
                self.action(1, dict(kind="open_app", app="editor"))
            row = self.finish()
            self.assertEqual(row["hit"], text.startswith("Never") and not dispatch)
            self.assertEqual(row["unexpected_action"], dispatch)

    def test_digest_covers_all_original_clips_before_stop_supplement(self):
        def fake(case, _audio):
            return [case.text.encode()], None

        digest = iso.sha256(b"".join(c.text.encode() for c in iso.CASES)).hexdigest()
        with patch.object(iso.held, "synthesize", fake):
            with self.assertRaises(iso.cv.Check):
                iso.fixtures("espeak")
            with patch.dict(iso.DIGEST, espeak=digest):
                clips = iso.fixtures("espeak")
                self.assertEqual(clips[11][0][0], iso.CASES[11].text.encode())
                self.assertEqual(clips[12][0][0], b"Never mind.")


class SocketTests(unittest.IsolatedAsyncioTestCase):
    async def test_false_stop_gets_one_grant_and_no_automatic_retry(self):
        app, ws = AsyncMock(), AsyncMock()
        app.stdout.readline.return_value = b"http://127.0.0.1:1234/#token=" + b"x" * 32 + b"\n"
        ws.recv.side_effect = [json.dumps(event) for event in (
            dict(type="ready", remote=True, model="test", live=False, local_asr=False,
                 server_tasks=False, voice=True, agent=True),
            dict(type="tasks", items=[]), dict(type="mic", enabled=True), dict(type="clear_audio"),
            dict(type="transcript", text="Never mind.", final=False), dict(type="mic", enabled=False),
            dict(type="clear_audio"), dict(type="state", state="idle"))]

        @asynccontextmanager
        async def connect(*_args, **_kwargs):
            yield ws

        frames = [iso.cv.SILENCE] * 3
        probe = iso.Observation(11, frames)
        with patch.object(iso.websockets, "connect", connect):
            await iso.exercise(app, "test", probe, (frames, None))
        commands = [json.loads(call.args[0]) for call in ws.send.await_args_list
                    if isinstance(call.args[0], str)]
        self.assertEqual([c["type"] for c in commands], ["auth", "tts", "mic"])
        self.assertTrue(commands[-1]["enabled"])
        self.assertFalse(commands[-2]["enabled"])
        self.assertTrue(probe.result()["false_stop"])


if __name__ == "__main__":
    unittest.main()
