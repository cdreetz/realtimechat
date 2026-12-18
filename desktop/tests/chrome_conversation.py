"""Pinned two-turn voice preview on a private Prime gateway, no live mode.

python3 -IB tests/chrome_conversation.py --sandbox ID --binary /path/to/realtime-desktop \
    --clip /tmp/early.pcm --follow /tmp/right.pcm

One controller, one mic grant and one ASR socket. Neither the input nor
the reply PCM goes through a device. Times are from each clip's first frame.
Follow-up cursors include VAD preroll. Lag is buffered PCM at the local relay,
not GPU elapsed time. crossed_commit refers to the relay seeing the outbound
commit before the returning partial. Panel delivery is observed separately.
Use --expect-early-followup to require the second dispatch at the ordinary
speech endpoint, before the final. The default requires final-only dispatch.
"""
import argparse
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import stat
import sys
from time import monotonic
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_layout_relay as gate
import chrome_layout_voice as layout
import early_chrome_voice as early
import placement_relay as base
from early_chrome_relay import EARLY_SHA, EarlyRelay
from forecast_voice import Voice, ms, send
from continuous_voice import Check, SILENCE, require


HELPERS = {
    "d9192f16f21381db80ad7b8457f23eace9d1c11e2250ea992dc7b050b5f56565": 41,
    "4696b978ca6bcb2bb03956abb475e94e6de031956a11b2786a416d2db0a9dd5a": 42,
    "a47ada61a884d55ada2ebb0add549dd93a18dcecc1193f822e2b4c1d69a112cb": 43,
}
RIGHT_SHA = "5980be15842c6a59d16f601622e330db98a904335bf404031b49c7131ea3a490"


def exact_motion(text):
    # Diagnostic only. Do not treat an embedded punctuation boundary,
    # incomplete ellipsis or similar-sounding word as a stable command.
    return bool(re.fullmatch(r"Move it right[.!]?", text, re.I | re.ASCII))


def motion_prefix(text):
    return bool(re.fullmatch(r"Move(?: it)?[.!]?", text, re.I | re.ASCII))


def read_follow(path):
    # The original placement clip loader requires at least one second.
    # This pinned follow-up is exactly 48 frames (960 ms).
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and stat.S_IMODE(info.st_mode) in (0o400, 0o600) and info.st_size == 46080,
                "Expected the private 960 ms synthetic follow-up.")
        pcm = stream.read(46081)
    require(len(pcm) == 46080 and sha256(pcm).hexdigest() == RIGHT_SHA, "Wrong follow-up clip.")
    return pcm


def verified(path):
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and not info.st_mode & 0o022 and 0 < info.st_size < 256 << 20,
                "Expected a private copy of the packaged helper.")
        digest = sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    require(digest.hexdigest() in HELPERS, "Unverified preview helper.")
    return HELPERS[digest.hexdigest()]


class Segment:
    """Check outgoing audio bytes, allowing up to 300 ms of prior silent VAD history."""
    def __init__(self, clip, follow):
        head = 15 if follow else 0
        self.head_bytes = head * 960
        self.offsets = list(range(0, (head + 1) * 960, 960))
        self.audio = SILENCE * head + clip + SILENCE * 60
        self.end = head * 960 + len(clip)
        self.sent = self.decoded = self.partials = 0
        self.commit = None
        self.start = None
        self.trace = []

    def observe(self, text, count):
        base.require(type(count) is int and self.decoded < count <= self.sent // 2
                     and self.partials < 64, "progress")
        if self.start is not None:
            self.trace.append(dict(elapsed_ms=ms(self.start), exact=exact_motion(text),
                                   decoded_samples=count, advance_samples=count - self.decoded,
                                   sent_samples=self.sent // 2, lag_ms=round((self.sent // 2 - count) / 24, 2),
                                   crossed_commit=self.commit is not None))
        self.decoded = count
        self.partials += 1

    def report(self, row):
        row["gateway_trace"] = self.trace
        if self.commit is not None:
            row["commit_ms"] = round((self.commit - self.start) * 1000, 2)
            if "last_audible_sent_ms" in row:
                row["audio_end_to_commit_ms"] = round(row["commit_ms"] - row["last_audible_sent_ms"], 2)
            if len(self.offsets) == 1:
                row["preroll_ms"] = (self.head_bytes - self.offsets[0]) // 48

    def append(self, data):
        base.require(self.commit is None and data and len(data) % 960 == 0, "pcm_order")
        offsets = [i for i in self.offsets if self.audio.startswith(data, i + self.sent)]
        base.require(offsets, "pcm_mismatch")
        self.offsets = offsets
        self.sent += len(data)

    def finish(self):
        base.require(self.commit is None and any(i + self.sent >= self.end for i in self.offsets),
                     "pcm_incomplete")
        self.commit = monotonic()


class Observer(base.Relay):
    """Observe every actual hypothesis, including blanks, errors in wording and revisions."""
    _question = EarlyRelay._question

    def __init__(self, port, token, verify, first, follow):
        super().__init__(port, token, verify_tunnel=verify, preview=True)
        base.require(sha256(first).hexdigest() == EARLY_SHA and sha256(follow).hexdigest() == RIGHT_SHA,
                     "clip")
        self.segments = [Segment(first, False), Segment(follow, True)]
        self.voices = [Voice(), Voice()]
        self.index = 0
        self._reply = ""
        self._tts_pumps = {}
        self.metrics["tts_upgrades"] = 0
        self.stream_done = False

    def next_turn(self):
        # The helper opens a fresh voice socket at each onset. Re-arm just
        # that one-use slot after the first complete answer, never ASR/chat.
        m = self.metrics
        base.require(self.index == 0 and self.stream_done and m["asr_finals"] == 1
                     and m["tts_connections"] == m["tts_upgrades"] == m["chat_requests"] == 1
                     and m["tts_done"] == m["tts_speaks"] > 0, "turn_order")
        self.index = 1
        m["tts_connections"] = 0

    async def _pump(self, reader, writer, sending, asr):
        if not asr:
            # Count successful upgrades once, when the request pump starts.
            # The inherited tts_connections field is a per-turn admission slot.
            if sending:
                self.metrics["tts_upgrades"] += 1
            self._tts_pumps[asyncio.current_task()] = self.index
        await super()._pump(reader, writer, sending, asr)

    async def _asr(self, frame, sending):
        m = self.metrics
        seg = self.segments[self.index]
        if sending and frame.opcode == base.OP_BINARY:
            base.require(self._configured, "pcm_order")
            seg.append(frame.data)
            m["asr_bytes"] += len(frame.data)
            return
        base.require(frame.opcode == base.OP_TEXT)
        item = base.message(frame.data)
        if sending and not self._configured:
            return await super()._asr(frame, True)
        base.require(type(item.get("segment")) is int and item["segment"] == self.index + 1
                     and m["asr_finals"] == self.index and seg.sent, "asr_order")
        if sending:
            base.require(item == dict(base.COMMIT, segment=self.index + 1), "asr_commit")
            seg.finish()
            m["asr_commits"] += 1
            return
        # Reuse the single-segment schema validator on a copy. The original
        # frame, including its actual segment ordinal, always passes through.
        base.validate_transcript(dict(item, segment=1), seg.sent // 2)
        if item["final"]:
            base.require(seg.commit is not None, "asr_order")
            seg.commit_to_final_ms = ms(seg.commit)
            m["asr_finals"] += 1
        else:
            seg.observe(item["text"], item.get("decoded_samples"))
            m["asr_partials"] += 1

    async def _answer(self, source, writer, status, fields):
        stream = gate._Stream(source, "transfer-encoding" in fields, self)
        await super()._answer(stream, writer, status, fields)
        base.require(stream.done, "chat_incomplete")
        self.stream_done = True

    def _tts(self, frame, sending):
        base.require(self._tts_pumps[asyncio.current_task()] == self.index
                     and self.metrics["tts_connections"] == 1, "stale_voice")
        voice = self.voices[self.index]
        if sending:
            target = early.PREVIEW if self.index else " ".join(self._reply.split())
            phrase = base.message(frame.data).get("text")
            base.require(self.metrics["asr_finals"] == self.index + 1 and type(phrase) is str,
                         "speech_order")
            spoken = " ".join([*voice.parts, phrase])
            base.require(target == spoken or target.startswith(spoken + " "), "speech_scope")
        super()._tts(frame, sending)
        voice.observe(frame, sending)


class Panel:
    """Digest all received audio, including frames consumed by early.measure."""
    def __init__(self, ws):
        self.ws, self.send = ws, ws.send
        self.start = monotonic()
        self.size = 0
        self.digest = sha256()
        self.reply = None
        self.audible = False

    async def recv(self):
        raw = await self.ws.recv()
        if isinstance(raw, bytes):
            if not self.size:
                self.first = ms(self.start)
            self.last = ms(self.start)
            self.size += len(raw)
            self.digest.update(raw)
            self.audible |= any(abs(v) > 120 for v in memoryview(raw).cast("h"))
        else:
            item = json.loads(raw)
            if item["type"] == "reply" and item["final"]:
                require(self.reply is None and not item.get("interrupted"), "Invalid final reply.")
                self.reply = " ".join(item["text"].split())
        return raw

    def complete(self, voice, expected):
        require(self.reply == " ".join(expected.split()) and self.size <= voice.size,
                "Panel reply does not match the gateway.")
        if (not self.size or self.size < voice.size or voice.done != len(voice.parts)
                or self.reply != " ".join(voice.parts)):
            return False
        require(self.audible and self.digest.digest() == voice.digest.digest(),
                "Missing or corrupted reply audio.")
        return True

    async def drain(self, relay, row, *, receipt=early.PREVIEW):
        i = relay.index
        seg, voice = relay.segments[i], relay.voices[i]
        expected = receipt if i else relay._reply
        while not self.complete(voice, expected) or not relay.stream_done:
            require(not relay.failed.is_set(), "Gateway stream rejected.")
            try:
                item = await asyncio.wait_for(layout.packet(self), 0.1)
            except asyncio.TimeoutError:
                continue  # done is a provider marker, not a panel event
            require(isinstance(item, bytes), "Unexpected event during playback.")
        row.update(complete=True, gateway_partials=seg.partials, commit_to_final_ms=seg.commit_to_final_ms,
                   phrases=voice.done, audio_ms=round(self.size / 48, 2),
                   pcm_start_ms=self.first, pcm_end_ms=self.last)


async def followup(panel, pcm, row, ident, segment, *, receipt=early.PREVIEW, endpoint=False):
    source = early.Input(panel, pcm, row)
    segment.start = source.start
    row["panel_trace"] = []
    second = None
    matches = 0
    sender = asyncio.create_task(early.feed(source, pcm + SILENCE * 60, source.start))
    try:
        await layout.expect(panel, "clear_audio")
        await layout.expect(panel, "state", state="hearing")
        while True:
            item = await layout.packet(panel)
            require(isinstance(item, dict), "Audio before follow-up final.")
            if item["type"] == "action":
                require(endpoint and source.sent >= source.frames and matches >= 3
                        and item["action"] == layout.RIGHT and item["early"] is True,
                        "Unexpected early follow-up action.")
                if item["status"] == "running":
                    require(second is None and type(item["id"]) is int and 0 < item["id"] < 2**53
                            and item["id"] != ident and item["detail"] == "", "Invalid follow-up dispatch.")
                    second = item["id"]
                    row["dispatch_ms"] = ms(source.start)
                else:
                    require(second is not None and item["id"] == second and item["status"] == "done"
                            and item["detail"] == receipt and "done_ms" not in row,
                            "Invalid early follow-up receipt.")
                    row["done_ms"] = ms(source.start)
                continue
            require(item["type"] == "transcript" and (second is None or item["final"]),
                    "Unexpected event before follow-up final.")
            if item["final"]:
                row["final_ms"] = ms(source.start)
                require(source.sent >= source.frames and exact_motion(item["text"]),
                        "Follow-up recognition failed.")
                break
            row["panel_partials"] = row.get("panel_partials", 0) + 1
            match = exact_motion(item["text"])
            matches = matches + 1 if match else 0
            row["panel_trace"].append(dict(elapsed_ms=ms(source.start), exact=match,
                                           prefix=motion_prefix(item["text"])))
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        segment.report(row)
        require(not isinstance(result, Exception), "Paced follow-up failed.")
    await layout.expect(panel, "state", state="thinking")
    row["early"] = second is not None
    if second is None:
        second = await layout.dispatch(panel, layout.RIGHT, ident)
        row["dispatch_ms"] = ms(source.start)
    if "done_ms" not in row:
        await layout.expect(panel, "action", id=second, action=layout.RIGHT, early=row["early"],
                            status="done", detail=receipt)
        row["done_ms"] = ms(source.start)
    if "commit_ms" in row:
        # Commit and panel events arrive on separate sockets. Their arrival
        # order can invert by a few ms even with commit enqueued first.
        row["commit_to_dispatch_ms"] = round(row["dispatch_ms"] - row["commit_ms"], 2)
    await layout.expect(panel, "reply", text=receipt, final=False)
    await layout.expect(panel, "reply", text=receipt, final=True)
    await layout.expect(panel, "state", state="listening")
    early.timings(row)


async def conversation(ws, relay, first, follow, row, *, left=early.PREVIEW, right=early.PREVIEW,
                       after_left=None, after_right=None, endpoint=False):
    row["stage"] = "opening"
    panel = Panel(ws)
    initial = row["first"] = {}
    try:
        ident = await early.measure(panel, first, initial, True, receipt=left)
    finally:
        initial["panel_partials"] = len(initial.pop("partials", []))
        initial.pop("transcript", None)
    if after_left is not None:
        await after_left()
    row["stage"] = "first_audio"
    await panel.drain(relay, initial)
    relay.next_turn()
    row["stage"] = "followup"
    panel = Panel(ws)
    other = row["follow"] = {}
    await followup(panel, follow, other, ident, relay.segments[1], receipt=right, endpoint=endpoint)
    if after_right is not None:
        await after_right()
    row["stage"] = "follow_audio"
    await panel.drain(relay, other, receipt=right)
    row["stage"] = "stop"
    start = monotonic()
    await ws.send('{"type":"stop"}')
    await layout.expect(ws, "mic", enabled=False)
    await layout.expect(ws, "clear_audio")
    row["stop_clear_ms"] = ms(start)
    await layout.expect(ws, "state", state="idle")
    await send(ws, type="heartbeat", id=1)
    await layout.expect(ws, "heartbeat", id=1)
    early.check_timing(initial)
    require(initial["done_before_audio_end_ms"] > 0, "Late Chrome receipt.")
    if endpoint:
        require(other["early"] and other["dispatch_before_final_ms"] > 0,
                "No follow-up dispatch before final.")


def run(args, row):
    row["helper_build"] = verified(args.binary)
    follow = read_follow(args.follow)
    args.sha256, args.write_clip, args.tts, args.port = EARLY_SHA, None, True, 9041
    preview = layout.preview

    async def route(args, first, row, token, port, verify):
        relay = Observer(port, token, verify, first, follow)

        async def trial(ws, pcm, record, tts, live):
            require(not live and tts, "Expected voice preview.")
            await conversation(ws, relay, pcm, follow, record, endpoint=args.expect_early_followup)

        try:
            async with relay:
                row["stage"] = "helper"
                require(verified(args.binary) == row["helper_build"], "Changed helper.")
                with patch.object(layout, "trial", trial):
                    await preview(args, first, row, relay._key, int(relay._host.split(":")[1]), verify)
            m = relay.metrics
            require(not relay.failed.is_set() and m["asr_finals"] == m["asr_commits"] == 2
                    and m["asr_connections"] == m["chat_requests"] == 1 and m["tts_upgrades"] == 2
                    and not m["withheld"] and m["tts_done"] == m["tts_speaks"],
                    "Bad provider sequence.")
        finally:
            row["gateway"] = {k: v for k, v in relay.metrics.items() if k != "tts_connections"}
            if relay.reason:
                row["refusal"] = relay.reason

    row["stage"] = "preflight"
    # Reuse the packaged-test tunnel ownership checks, health/profile
    # verification, disposable HOME, shutdown and preview-only command.
    with patch.object(layout, "preview", route):
        layout.run(args, row)


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--sandbox", required=True)
    parser.add_argument("--expect-early-followup", action="store_true")
    for name in ("binary", "clip", "follow"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if not __debug__ or sys.platform != "darwin" or not re.fullmatch("[a-z0-9]{24}", args.sandbox):
        parser.error("Requires macOS, assertions and a private Prime sandbox.")
    row = dict(passed=False, stage="fixtures")
    try:
        run(args, row)
        row.update(passed=True, stage="complete")
    except (Exception, KeyboardInterrupt) as exc:
        row["error"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
    row.pop("input_sha256", None)
    print(json.dumps(row, separators=(",", ":")), flush=True)
    return int(not row["passed"])


if __name__ == "__main__":
    sys.exit(main())
