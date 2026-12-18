"""One pinned synthetic Chrome + Gmail + Texas request. macOS and websockets 15.

Use ZIP --sha256 HEX --sandbox ID --clip FILE --live-weather --preview first.
--allow-chrome uses launch-only with an existing Chrome window. The observer
checks Chrome activation and restores prior focus only if nothing changed.
No Gmail navigation, mic, playback, screen capture, chat or positive decision.
"""
import argparse
import asyncio
from contextlib import AsyncExitStack, ExitStack
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_voice as chrome
import forecast_voice as speech
import mac_chrome_layout as observer
import mac_placement as host
import placement_relay as base
from continuous_voice import Check, SILENCE, require


DIGEST = "9ddb6ff8967ef8bc13343f2e7a02b1477dfb0b7df97507fb82cd18e1b6aa4bff"
REFERENCE = speech.LONG.lower().replace("|", " ").rstrip("?").split()
FIRST_ELIGIBLE = REFERENCE.index("last") + 1
REVIEW_CUE = "Review the search in the panel."
FORECAST_WORDS = set(("forecasts for three texas cities this weekend in fahrenheit dallas austin "
                      "and houston highs saturday sunday to storms rain wintry weather fog possible "
                      "parts unavailable forecast mostly sunny clear partly cloudy high of tonight's low").split())


def recording(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as src:
        info = os.fstat(fd)
        require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                and stat.S_IMODE(info.st_mode) in (0o400, 0o600) and info.st_size == 447360,
                "Expected a private 9.32 second recording.")
        pcm = src.read(447361)
    require(sha256(pcm).hexdigest() == DIGEST, "Wrong fixture.")
    return pcm


def literal(text):
    if not re.fullmatch(r"[A-Za-z.,!? ]{1,512}", text):
        return 0
    words = re.findall("[a-z]+", text.lower())
    return len(words) if words == REFERENCE[:len(words)] else 0


class Gate(base.Relay):
    """The relay is the only client with the real SSH tunnel key."""
    def __init__(self, port, key, verify, pcm, preflight, *, review_cue=False):
        super().__init__(port, key, verify_tunnel=verify, preview=preflight is None)
        base.require(sha256(pcm).hexdigest() == DIGEST, "clip")
        base.require(not review_cue or not self._preview, "cue_mode")
        self._chat_claimed = True  # Reject HTTP before opening an upstream socket.
        self._pcm = pcm + SILENCE * 60
        self._end = len(pcm)
        self._guard = preflight
        self._armed = False
        self.dispatched = False
        self._decoded = 0
        self.trace = []
        self.voices = [speech.Voice()]
        # Keep the original forecast timing and byte-for-byte checks separate.
        self.cue = speech.Voice() if review_cue else None

    async def _preflight(self):
        allowed = await asyncio.wait_for(self._guard(), 1)
        base.require(allowed is None or allowed is True, "observer")
        tunnel = self._verify()
        base.require(tunnel is None or tunnel is True, "tunnel")
        base.require(not self.failed.is_set(), "late")

    async def _asr(self, frame, sending):
        m = self.metrics
        now = monotonic()
        if sending:
            if frame.opcode == base.OP_BINARY:
                base.require(self._pcm.startswith(frame.data, m["asr_bytes"]), "pcm")
                if not m["asr_bytes"]:
                    self.timing.mark("asr_first_pcm", now)
                self.timing.data["asr_bytes"] += len(frame.data)
            elif self._configured:
                base.require(m["asr_bytes"] >= self._end, "premature_commit")
                self.timing.asr(base.message(frame.data), True, now)
            return await super()._asr(frame, True)
        base.require(frame.opcode == base.OP_TEXT and m["asr_bytes"] and not m["asr_finals"], "order")
        item = base.message(frame.data)
        base.validate_transcript(item, m["asr_bytes"] // 2)
        length = literal(item["text"])
        if item["final"]:
            base.require(m["asr_commits"] and length == len(REFERENCE)
                         and (self._preview or self._armed), "final")
            if not self._preview and not self.dispatched:
                await self._preflight()
            m["asr_finals"] += 1
        else:
            count = item.get("decoded_samples")
            base.require(type(count) is int and self._decoded < count and len(self.trace) < 64, "cursor")
            self._decoded = count
            self.trace.append([speech.ms(self.timing.start), count, length])
            if not self._preview:
                # Never give a live helper a guessed or arbitrary fragment.
                if length == 0 or m["asr_commits"]:
                    m["withheld"] += 1
                    return False
                # The browser can change between "Chrome" and "last".
                # Recheck before every dispatchable update until the helper
                # reports a launch. A focus change is expected after that.
                if not self.dispatched and (length >= FIRST_ELIGIBLE or (length >= 5 and not self._armed)):
                    await self._preflight()
                    base.require(not m["asr_commits"], "late")
                    self._armed = True
            m["asr_partials"] += 1
        self.timing.asr(item, False, now)

    def _tts(self, frame, sending):
        m, forecast = self.metrics, self.voices[0]
        cue = self.cue
        voice = cue if cue and not cue.done else forecast
        base.require(m["asr_finals"] == 1 and not m["chat_requests"], "tts_order")
        if sending:
            base.require(frame.opcode == base.OP_TEXT and len(voice.parts) < 16, "tts_scope")
            item = base.message(frame.data)
            phrase = item.get("text")
            base.require(set(item) == {"type", "text"} and item["type"] == "speak"
                         and type(phrase) is str, "tts_scope")
            if voice is cue:
                base.require(not cue.parts and phrase == REVIEW_CUE, "review_cue")
            else:
                base.require(re.fullmatch(r"[A-Za-z0-9.,' -]{1,1024}", phrase)
                             and set(re.findall(r"[a-z']+", phrase.lower())) <= FORECAST_WORDS, "tts_scope")
        base.require(m["tts_bytes"] + len(frame.data) <= 60 * 48000, "tts_length")
        voice.observe(frame, sending)
        m.update(tts_speaks=len(forecast.parts) + (len(cue.parts) if cue else 0),
                 tts_bytes=forecast.size + (cue.size if cue else 0),
                 tts_done=forecast.done + (cue.done if cue else 0))


class Review:
    def __init__(self, ws, proc, row, relay):
        self.ws, self.proc, self.row = ws, proc, row
        self.relay = relay
        self.cue_bytes = 0
        self.cue_digest = sha256()
        self.cue_audible = False

    async def send(self, frame):
        require(isinstance(frame, bytes), "The recording feed can send only PCM.")
        await self.ws.send(frame)

    async def recv(self):
        while True:
            raw = await self.ws.recv()
            cue = self.relay.cue
            if not isinstance(raw, bytes) or cue is None:
                break
            # The ordered gateway sends a distinct done marker after each
            # phrase. The helper preserves every PCM packet boundary.
            if cue.done and self.cue_bytes == cue.size:
                break
            require(self.row.get("mail_approval") and "final_to_running_ms" in self.row
                    and raw and len(raw) % 2 == 0 and self.cue_bytes + len(raw) <= cue.size,
                    "Unexpected review audio.")
            if not self.cue_bytes:
                timing = self.relay.timing
                timing.mark("cue_speak", cue.first_speak)
                timing.mark("cue_gateway_pcm", cue.first_pcm)
                timing.mark("cue_helper_pcm")
                timing.stage("helper_final", "cue_helper_pcm")
                timing.stage("cue_speak", "cue_gateway_pcm")
                timing.stage("cue_gateway_pcm", "cue_helper_pcm")
                self.row["final_to_cue_pcm_ms"] = timing.stages["helper_final_to_cue_helper_pcm_ms"]
            self.cue_bytes += len(raw)
            self.cue_digest.update(raw)
            self.cue_audible |= max(memoryview(raw).cast("h")) > 120
        if isinstance(raw, str) and self.proc:
            item = json.loads(raw)
            if (item["type"] == "action" and item["action"] == chrome.ACTION
                    and item["status"] == "running"):
                self.relay.dispatched = True
            if (item["type"] == "action" and item["action"] == chrome.ACTION
                    and item["status"] == "done"):
                require(item["detail"] in chrome.LAUNCHES["chrome"][2]
                        and not self.row.get("focus_restored"), "Invalid activation.")
                self.row["observer_received_ms"] = speech.ms(self.start)
                await observer.verify(self.proc, "activated")
                self.row["focus_restored"] = True
        return raw

    def check_cue(self):
        cue = self.relay.cue
        if cue is not None:
            require(cue.parts == [REVIEW_CUE] and cue.done == 1 and self.cue_audible
                    and self.cue_bytes == cue.size and cue.digest.digest() == self.cue_digest.digest(),
                    "Missing or mismatched spoken review.")
            self.row.update(review_cue=True, review_audio_ms=round(self.cue_bytes / 48, 2))


async def check(helper, root, env, row, port, token, verify, pcm):
    live = row["live"]
    proc = None
    async def preflight():
        await observer.verify(proc, "preflight")
        row["preflight"] = True

    relay = Gate(port, token, verify, pcm, preflight if live else None,
                 review_cue=live and int(row["build"]) >= 53)
    try:
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(relay)
            args = [helper, "--launcher"] + (["--launch-only"] if live else [])
            child = await stack.enter_async_context(host.child(args, root, dict(env, **relay.env)))

            async def trial(ws, pcm, row, tts, mode):
                nonlocal proc
                require(mode is live and tts, "Invalid session mode.")
                if live:
                    row["stage"] = "observer"
                    proc = await stack.enter_async_context(host.child([root / "observer"], root, env))
                    await observer.verify(proc)
                row["stage"] = "speech"
                panel = Review(ws, proc, row, relay)
                panel.start = monotonic()
                pending = await speech.spoken_forecast(panel, relay, row, pcm, 0, live=live)
                panel.check_cue()
                if live:
                    row["stage"] = "decline"
                    require(row.get("focus_restored") and row.get("preflight")
                            and type(pending) is int and 0 < pending < 2**53, "Missing approval.")
                    await ws.send(json.dumps(dict(type="approve", id=pending, allow=False)))
                    rejected = await chrome.event(ws)
                    require(isinstance(rejected, dict) and rejected["type"] == "action"
                            and rejected["id"] == pending and rejected["action"] == speech.MAIL
                            and rejected["early"] is False and rejected["status"] == "cancelled"
                            and rejected["detail"] == "Search approval cancelled.",
                            "The review did not close cleanly.")
                    row["declined_after_audio"] = True
                row["stage"] = "stop"
                start = monotonic()
                await ws.send('{"type":"stop"}')
                await speech.expect(ws, row, "mic", enabled=False)
                await speech.expect(ws, row, "clear_audio")
                row["stop_ms"] = speech.ms(start)
                await speech.expect(ws, row, "state", state="idle")
                await speech.send(ws, type="heartbeat", id=1)
                await speech.expect(ws, row, "heartbeat", id=1)

            await chrome.session(child, pcm, row, True, live=live, trial=trial)
        verify()
        row["stage"] = "checks"
        m = relay.metrics
        require(not relay.failed.is_set() and m["asr_connections"] == m["asr_finals"] == m["asr_commits"] == 1
                and m["tts_connections"] == 1 and m["tts_done"] == m["tts_speaks"] > 0
                and m["chat_requests"] == row["model_starts"] == 0, "Unexpected provider sequence.")
        require(row["chrome_early"] and row["chrome_done_ms"] < row["timing"]["last_input_sent_ms"],
                "Chrome did not finish during speech.")
    finally:
        row.update(relay=relay.metrics, recognition_progress=relay.trace)
        if relay.reason:
            row["relay_refusal"] = relay.reason


def run(args, row):
    pcm = recording(args.clip)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    with ExitStack() as stack:
        root = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        env = dict(HOME=str(root), PATH="/usr/bin:/bin", RT_STATE_DIR=str(root / "state"), RT_FORECASTS="1")
        helper = host.prepare(args, root, env, row, chrome_observer=True)
        require(int(row["build"]) >= 44 and host.acceptance.signing.verify(root / host.acceptance.NAME),
                "Expected a tested Mac build with mixed activation.")
        row["stage"] = "private_tunnel"
        def stop(*_):
            raise KeyboardInterrupt
        events = host.connect.signal_pipe(stack, stop)
        proc, port = host.connect.tunnel(args.sandbox)
        stack.callback(host.connect.close, proc)
        token = host.connect.read_token(proc, lambda: None, events)
        monitor = host.connect.watch_ssh(proc, events, stack)
        def verify():
            host.connect.require_tunnel(proc, monitor)
        row["profile"] = host.connect.health(proc, monitor, port, token, "qwen", True)
        require(row["profile"] in host.connect.PRIVATE_VISION, "Expected private speech.")
        asyncio.run(asyncio.wait_for(check(helper, root, env, row, port, token, verify, pcm), 26))


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--sandbox", required=True)
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--live-weather", action="store_true", required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--allow-chrome", action="store_true")
    args = parser.parse_args()
    if not __debug__ or not re.fullmatch("[a-z0-9]{24}", args.sandbox) or not re.fullmatch("[0-9a-f]{64}", args.sha256):
        parser.error("Requires assertions, a Prime ID and trusted archive digest.")
    row = dict(stage="package", passed=False, mixed=True, extended=True, model_starts=0, live=args.allow_chrome)
    try:
        run(args, row)
        row.update(passed=True, stage="complete")
    except (Exception, KeyboardInterrupt) as exc:
        row["error"] = str(exc) if isinstance(exc, (host.Check, Check)) else type(exc).__name__
        tb = exc.__traceback__
        while tb:
            if Path(tb.tb_frame.f_code.co_filename).name in ("forecast_voice.py", "mac_mail_voice.py"):
                row["failed_line"] = tb.tb_lineno
                row["source"] = Path(tb.tb_frame.f_code.co_filename).name
            tb = tb.tb_next
    print(json.dumps(row, separators=(",", ":")))
    return int(not row["passed"])


if __name__ == "__main__":
    sys.exit(main())
