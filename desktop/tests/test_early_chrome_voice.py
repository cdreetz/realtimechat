"""Deterministic helper events and PCM marks. No synthesis, network or app."""
import asyncio
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import early_chrome_voice as e


LEAD = "Open a new Chrome window on the left, and explain"
TOPIC = LEAD + " how gravity."
ANSWER = "Gravity pulls objects toward the center of Earth."
PCM = b"\x80\x00" * (480 * 239) + e.SILENCE


def step(status, early, target=e.layout.NEW, ident=1):
    return dict(type="action", action=target, id=ident, status=status,
                early=early, detail=e.PREVIEW if status == "done" else "")


def stream(*, early=True, dispatch=3100, done=3300, prefix=LEAD, answer=ANSWER):
    # Use distinct clocks for audible frames, trailing quiet and finalization.
    # The final confirmation can complete while the host action is pending.
    events = [
        (80, dict(type="clear_audio")),
        (80, dict(type="state", state="hearing")),
        (710, dict(type="transcript", text="Open sensitive-fixture.", final=False)),
        (2800, dict(type="transcript", text=prefix, final=False)),
        (3070, dict(type="transcript", text=TOPIC, final=False)),
        (dispatch, step("running", early)),
        (done, step("done", early)),
        (5230, dict(type="transcript", text=e.PROMPT, final=True)),
        (5231, dict(type="state", state="thinking")),
        (5235, dict(type="metric", label="Model start")),
        (5330, dict(type="reply", text=answer[:7], final=False)),
        (5380, dict(type="reply", text=answer, final=True)),
        (5381, dict(type="state", state="listening")),
        (5410, e.SILENCE),
        (5420, b"\x80\x00" * 480),
        (5430, dict(type="mic", enabled=False)),
        (5431, dict(type="state", state="idle")),
        (5432, dict(type="clear_audio")),
        (5432, dict(type="state", state="hearing")),
        (5432, dict(type="transcript", text=e.layout.FOLLOW, final=True)),
        (5433, dict(type="state", state="thinking")),
        (5434, step("running", False, e.layout.RIGHT, 2)),
        (5460, step("done", False, e.layout.RIGHT, 2)),
        (5460, dict(type="reply", text=e.PREVIEW, final=False)),
        (5461, dict(type="reply", text=e.PREVIEW, final=True)),
        (5461, dict(type="state", state="idle")),
        (5462, dict(type="heartbeat", id=1)),
    ]
    return sorted(events, key=lambda pair: pair[0])


def pair_stream(*, count="two", tts=True, **kwargs):
    prompt = e.PAIR_PROMPT.replace("two", count)
    events = []
    for at, item in stream(**kwargs):
        if at >= 5430 or (not tts and isinstance(item, bytes)):
            continue
        if isinstance(item, dict):
            if item["type"] == "action":
                item["action"] = e.PAIR
            elif item["type"] == "transcript" and at > 710:
                item["text"] = prompt if item["final"] else " ".join(prompt.split()[:10 if at == 2800 else 12])
        events.append((at, item))
    if tts:
        events.append((5429, e.SILENCE))  # a buffered packet before Stop is acknowledged
    return events + [(5430, dict(type="mic", enabled=False)),
                     (5431, dict(type="clear_audio")),
                     (5432, dict(type="state", state="idle")),
                     (5433, dict(type="heartbeat", id=1))]


class Wire:
    def __init__(self, events):
        self.events = list(events)
        self.sent = []
        self.ready = asyncio.Event()

    async def send(self, packet):
        if not isinstance(packet, bytes):
            self.sent.append(json.loads(packet))

    async def recv(self):
        # A buffered recv need not yield to create_task on Python 3.12+.
        # Use one virtual clock and deliver only frames due by this event.
        await self.ready.wait()
        at, item = self.events.pop(0)
        while self.offset < len(self.clip) and self.offset // 48 <= at:
            self.now = self.offset // 48
            await self.source.send(self.clip[self.offset:self.offset + 960])
            self.offset += 960
        if isinstance(item, dict) and item["type"] == "transcript" and item["final"]:
            self.clip = b""
        self.now = at
        return item if isinstance(item, bytes) else json.dumps(item)

    async def feed(self, source, clip, start):
        self.source, self.clip, self.offset = source, clip, 0
        self.ready.set()


class Evidence(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, events, *, baseline=False):
        self.row = dict(baseline=baseline)
        self.ws = Wire(events)
        with patch.object(e, "feed", self.ws.feed), patch.object(e, "ms", lambda _: self.ws.now):
            await e.trial(self.ws, PCM, self.row, True, False)
        self.assertEqual(self.ws.events, [])
        self.assertEqual(self.ws.sent, [
            dict(type="tts", enabled=False), dict(type="mic", enabled=False),
            dict(type="text", text="Move it right.", final=True), dict(type="heartbeat", id=1),
        ])

    async def test_chronology_and_masked_partials(self):
        await self.exercise(stream())
        self.assertNotIn("sensitive", json.dumps(self.row))
        self.assertTrue(self.row["recognized"] and self.row["growth_before_dispatch"])
        self.assertEqual(self.row["last_audible_sample_ms"], 4780)
        self.assertEqual(self.row["last_audible_sent_ms"], 4760)
        self.assertEqual(self.row["last_input_sent_ms"], 4780)
        self.assertEqual(self.row["dispatch_before_audio_end_ms"], 1660)
        self.assertEqual(self.row["done_before_audio_end_ms"], 1460)
        self.assertEqual(self.row["dispatch_before_final_ms"], 2130)
        self.assertEqual(self.row["done_before_final_ms"], 1930)
        self.assertEqual(self.row["final_to_answer_ms"], 100)
        self.assertEqual(self.row["final_to_first_pcm_ms"], 180)
        self.assertEqual(self.row["final_to_audible_pcm_ms"], 190)
        trace = self.row["opening_trace"]
        self.assertEqual([p["elapsed_ms"] for p in trace], [710, 2800, 3070])
        self.assertEqual([p["gap_ms"] for p in trace], [None, 2090, 270])
        self.assertEqual([p["relation"] for p in trace], ["first", "revision", "extends"])
        dispatch = trace[self.row["partials_at_dispatch"] - 1]
        self.assertTrue(dispatch["growth"])
        self.assertEqual(dispatch["prefix"], 12)
        self.assertFalse(dispatch["literal"])  # comma at join
        for token in ("chrome", "sensitive", "gravity", "open ", "explain"):
            self.assertNotIn(token, json.dumps(trace).lower())

    def test_only_structural_alignment_identifiers(self):
        for phrase, count, kind in [
            ("", 0, "empty"),
            ("...", 0, "empty"),
            ("Open a new", 3, "prefix"),
            ("Open a new Chro", 3, "truncated_word"),
            ("Open a new other Chrome window", 3, "extra"),
            ("Open a new other unrelated Chrome window", 3, "extra"),
            ("Open Chrome window", 1, "missing"),
            ("Open a new Chrome window the on left", 5, "swapped"),
            ("Open a new other window", 3, "substitution"),
            ("Open a new other", 3, "different_tail"),
            ("Open a new other unknown", 3, "mixed"),
            ("Open 中文", 0, "non_ascii"),
            (e.PROMPT, 16, "full"),
            (e.PROMPT + " Extra.", 16, "extra_tail"),
        ]:
            self.assertEqual(e.shape(phrase, e.words(phrase)), (count, kind))
        self.assertTrue(e.opening_observation([], e.words(TOPIC), TOPIC.replace(",", ""),
                                              10, None, False)["literal"])

    async def test_extra_word_can_extend_but_must_fail_fixture_growth(self):
        events = stream()
        for _, item in events:
            if isinstance(item, dict) and item["type"] == "transcript" and not item["final"]:
                item["text"] = item["text"].replace("Chrome", "Google Chrome")
        with self.assertRaisesRegex(e.Check, "growing"):
            await self.exercise(events)
        trace = self.row["opening_trace"]
        dispatch = trace[self.row["partials_at_dispatch"] - 1]
        self.assertTrue(self.row["recognized"])
        self.assertEqual(dispatch["relation"], "extends")
        self.assertEqual(dispatch["shape"], "extra")
        self.assertEqual(dispatch["prefix"], 3)
        self.assertFalse(dispatch["growth"])
        self.assertNotIn("google", json.dumps(trace).lower())
        self.assertNotIn("first_growth_ms", self.row)

    async def test_repetition_shortening_and_later_growth_stay_distinct(self):
        events = stream() + [
            (3080, dict(type="transcript", text=TOPIC, final=False)),
            (3090, dict(type="transcript", text=LEAD, final=False)),
            (3500, dict(type="transcript", text=TOPIC, final=False)),
        ]
        with self.assertRaisesRegex(e.Check, "growing"):
            await self.exercise(sorted(events, key=lambda pair: pair[0]))
        trace = self.row["opening_trace"]
        self.assertEqual([p["relation"] for p in trace[-3:]], ["same", "shorter", "extends"])
        self.assertEqual([p["growth"] for p in trace[-3:]], [False, False, True])
        self.assertEqual(self.row["partials_at_dispatch"], 5)
        self.assertFalse(self.row["growth_before_dispatch"])

    async def test_stop_keeps_feeding_and_rejects_late_work(self):
        for late in (False, True):
            events = [(at, event) for at, event in stream() if at <= 3300]
            events.extend([(3310, dict(type="mic", enabled=False)),
                           (3311, dict(type="clear_audio")),
                           (3312, dict(type="state", state="idle"))])
            if late:
                events.append((5230, dict(type="transcript", text=e.PROMPT, final=True)))
            events.append((6040, dict(type="heartbeat", id=1)))
            ws = Wire(events)
            row = dict(stop_after_action=True)
            with patch.object(e, "feed", ws.feed), patch.object(e, "ms", lambda _: ws.now):
                if late:
                    with self.assertRaisesRegex(e.Check, "heartbeat"):
                        await e.trial(ws, PCM, row, True, False)
                else:
                    await e.trial(ws, PCM, row, True, False)
                    self.assertEqual(row["last_input_sent_ms"], 4780)
                    self.assertNotIn("final_ms", row)
            self.assertEqual(ws.sent, [dict(type="stop"), dict(type="heartbeat", id=1)])

    async def test_final_only_is_an_explicit_baseline_and_misses_keep_timings(self):
        events = stream(early=False, dispatch=5232, done=5237)
        with self.assertRaisesRegex(e.Check, "before final"):
            await self.exercise(events)
        self.assertEqual(self.row["dispatch_before_final_ms"], -2)
        self.assertEqual(self.row["done_before_final_ms"], -7)
        self.assertIn("followup_done_ms", self.row)
        await self.exercise(events, baseline=True)
        with self.assertRaisesRegex(e.Check, "baseline"):
            await self.exercise(stream(), baseline=True)

    async def test_endpoint_quiet_and_pending_native_work_are_separate(self):
        with self.assertRaisesRegex(e.Check, "audible"):
            await self.exercise(stream(dispatch=4810, done=4811))
        self.assertLess(self.row["dispatch_before_audio_end_ms"], 0)
        self.assertGreater(self.row["dispatch_before_final_ms"], 0)
        with self.assertRaisesRegex(e.Check, "receipt"):
            await self.exercise(stream(done=5250))
        self.assertEqual(self.row["done_before_final_ms"], -20)
        e.check_timing(self.row, require_early_receipt=False)

    async def test_premature_final_still_fails_before_last_input_frame(self):
        events = [(4779 if at == 5230 else at, item) for at, item in stream()]
        with self.assertRaisesRegex(e.Check, "Premature speech boundary"):
            await self.exercise(events)
        self.assertEqual(self.row["last_audible_sent_ms"], 4760)
        self.assertNotIn("last_input_sent_ms", self.row)

    async def test_no_growth_from_repetition_or_wrong_window(self):
        for prefix in (TOPIC, LEAD.replace("left", "right"), LEAD.replace("new ", ""),
                       LEAD + " instead", "Open a new Chrome window on the left and"):
            with self.assertRaisesRegex(e.Check, "growing"):
                await self.exercise(stream(prefix=prefix))
        self.assertFalse(e.growing(e.words(LEAD), e.words(LEAD + " how")))
        self.assertTrue(e.growing(e.words(LEAD.upper()), e.words(TOPIC)))

    async def test_unexpected_actions_requests_and_replies_fail(self):
        for extra in (step("running", True), step("done", True),
                      step("running", True, dict(kind="chrome", mode="open")),
                      dict(type="metric", label="Model start"),
                      dict(type="preview", actions=[e.layout.NEW])):
            events = stream() + [(3101, extra)]
            with self.assertRaises(e.Check):
                await self.exercise(sorted(events, key=lambda pair: pair[0]))
        with self.assertRaisesRegex(e.Check, "explanation"):
            await self.exercise(stream(early=False, dispatch=5232, done=5237,
                                       answer="I opened a Chrome window."), baseline=True)


class PairEvidence(unittest.IsolatedAsyncioTestCase):
    def test_shifted_export_prepends_whole_frames_and_hashes_actual_input(self):
        with TemporaryDirectory() as root:
            for lead in (40, 80):
                clip = Path(root) / f"pair-{lead}.pcm"
                out = StringIO()
                args = ["test", "--pair", "--write-clip", str(clip), "--lead-in-ms", str(lead)]
                with patch.object(sys, "argv", args), patch.object(sys, "platform", "linux"), \
                        patch.object(e.layout.voice, "fixture", return_value=PCM), \
                        patch.object(e.logging, "disable"), redirect_stdout(out):
                    self.assertEqual(e.main(), 0)
                expected = bytes(48 * lead) + PCM
                self.assertEqual(clip.read_bytes(), expected)
                row = json.loads(out.getvalue())
                self.assertEqual(row["lead_in_ms"], lead)
                self.assertEqual(row["input_sha256"], sha256(expected).hexdigest())

    def test_pair_export_with_pause_preserves_both_clauses(self):
        held = e.layout.voice.held
        original = held.CASES
        with patch.object(held, "piper_audio", return_value=None), \
                patch.object(held, "trimmed", side_effect=[[b"first"], [b"second"]]) as trim:
            self.assertEqual(e.pair_with_pause(), b"first" + bytes(4800) + b"second")
        self.assertIs(held.CASES, original)
        self.assertEqual([item.args[0] for item in trim.call_args_list],
                         ["Open two new Chrome windows side by side.",
                          "And explain how gravity works on planet Earth."])

    async def exercise(self, events, *, baseline=False, tts=True, stop=False, live=False):
        self.row = dict(pair=True, baseline=baseline, stop_after_action=stop)
        self.ws = Wire(events)
        with patch.object(e, "feed", self.ws.feed), patch.object(e, "ms", lambda _: self.ws.now):
            await e.trial(self.ws, PCM, self.row, tts, live)
        self.assertEqual(self.ws.events, [])
        self.assertEqual(self.ws.sent, [dict(type="stop"), dict(type="heartbeat", id=1)])
        self.assertEqual(self.row["pair_operations"], 1)
        self.assertNotIn("followup_done_ms", self.row)

    def test_export_uses_pair_prompt_and_leaves_original_fixtures_intact(self):
        command, target = e.layout.PROMPT, dict(e.layout.NEW)
        original = e.layout.voice.PROMPT

        def render():
            self.assertEqual(e.layout.PROMPT, command)
            self.assertEqual(e.layout.NEW, target)
            self.assertEqual(e.layout.voice.PROMPT, "Open two new Chrome windows side by side "
                             "and explain how gravity works on planet Earth.")
            return PCM

        with TemporaryDirectory() as root:
            clip = Path(root) / "pair.pcm"
            out = StringIO()
            with patch.object(sys, "argv", ["test", "--pair", "--write-clip", str(clip)]), \
                    patch.object(sys, "platform", "linux"), patch.object(e.layout.voice, "fixture", render), \
                    patch.object(e.logging, "disable"), redirect_stdout(out):
                self.assertEqual(e.main(), 0)
            self.assertEqual(clip.read_bytes(), PCM)
            row = json.loads(out.getvalue())
            self.assertEqual(row["input_sha256"], sha256(PCM).hexdigest())
            self.assertTrue(row["passed"] and row["pair"] and row["export_only"])
            self.assertEqual(row["reference"], e.PAIR_PROMPT)
        self.assertEqual(e.layout.voice.PROMPT, original)
        self.assertEqual(e.layout.PROMPT, command)
        self.assertEqual(e.layout.NEW, target)

    async def test_one_pair_no_followup_and_masked_growth_with_either_count(self):
        for count in ("two", "2"):
            for tts in (False, True):
                await self.exercise(pair_stream(count=count, tts=tts), tts=tts)
                trace = self.row["opening_trace"]
                self.assertEqual([r["prefix"] for r in trace], [1, 10, 12])
                self.assertEqual([r["growth"] for r in trace], [False, False, True])
                self.assertTrue(self.row["recognized"] and self.row["on_topic"] and trace[-1]["literal"])
                self.assertNotIn("sensitive", json.dumps(self.row))
                self.assertEqual(self.row["dispatch_before_audio_end_ms"], 1660)
                self.assertEqual(self.row["final_to_answer_ms"], 100)
                self.assertEqual("audible_pcm_ms" in self.row, tts)

    async def test_pair_requires_adjacent_unrevised_growth_and_exact_final(self):
        for replacement in ("Open one new Chrome windows side by side and explain",
                            "Open two Chrome windows side by side and explain",
                            "Open two new Chrome windows side by side and explain how gravity",
                            "Open 2 new Chrome windows side by side and explain"):
            events = pair_stream()
            next(item for at, item in events if at == 2800)["text"] = replacement
            with self.assertRaisesRegex(e.Check, "growing"):
                await self.exercise(events)
        for wrong in ("three", "02", "to", "secret-fixture"):
            events = pair_stream()
            next(item for at, item in events if at == 5230)["text"] = e.PAIR_PROMPT.replace("two", wrong)
            with self.assertRaisesRegex(e.Check, "exact command"):
                await self.exercise(events)
            self.assertNotIn(wrong, self.row["transcript"].split())

    async def test_pair_baseline_is_final_only_and_live_is_refused(self):
        events = pair_stream(early=False, dispatch=5232, done=5237)
        await self.exercise(events, baseline=True)
        self.assertEqual(self.row["final_to_dispatch_ms"], 2)
        with self.assertRaisesRegex(e.Check, "before final"):
            await self.exercise(events)
        with self.assertRaisesRegex(e.Check, "49 baseline"):
            await self.exercise(pair_stream(), baseline=True)
        with self.assertRaisesRegex(e.Check, "Preview"):
            await self.exercise(pair_stream(), live=True)
        self.assertEqual(self.ws.sent, [])

    async def test_no_extra_operation_or_model_call_even_behind_pcm(self):
        for extra in (step("running", True), step("running", False, e.PAIR, 3),
                      step("done", True, e.PAIR), dict(type="metric", label="Model start")):
            events = pair_stream() + [(5429, extra)]
            with self.assertRaises(e.Check):
                await self.exercise(sorted(events, key=lambda x: x[0]))
        events = pair_stream()
        next(item for at, item in events if at == 3100)["action"] = e.layout.NEW
        with self.assertRaisesRegex(e.Check, "Unexpected Chrome action"):
            await self.exercise(events)
        with self.assertRaisesRegex(e.Check, "explanation"):
            await self.exercise(pair_stream(answer=ANSWER + " I opened two windows."))

    async def test_stop_before_pair_final_rejects_late_work(self):
        events = [(at, event) for at, event in pair_stream() if at <= 3300]
        events.extend([(3310, dict(type="mic", enabled=False)),
                       (3311, dict(type="clear_audio")),
                       (3312, dict(type="state", state="idle")),
                       (6040, dict(type="heartbeat", id=1))])
        await self.exercise(events, stop=True)
        self.assertEqual(self.row["last_input_sent_ms"], 4780)
        self.assertNotIn("final_ms", self.row)
        for late in (dict(type="transcript", text=e.PAIR_PROMPT, final=True),
                     step("running", True, e.PAIR, 2), e.SILENCE):
            with self.assertRaisesRegex(e.Check, "heartbeat"):
                await self.exercise(events[:-1] + [(5230, late), events[-1]], stop=True)


if __name__ == "__main__":
    unittest.main()
