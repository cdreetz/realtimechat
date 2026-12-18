"""Opt-in speech → public NWS forecast → speech, then spoken Stop in preview.

From desktop/ on a Prime Linux host with the normal gateway running:
    export RT_GATEWAY_TOKEN_FILE="$HOME/rt/gateway.token"
    export RT_PIPER_PYTHON="$HOME/rt/voice/bin/python"
    export RT_PIPER_MODEL="$HOME/rt/models/en_US-ljspeech-medium.onnx"
    python3 -B tests/forecast_voice.py --binary target/release/realtime-desktop --live-weather

Use --port to override 9041. For an isolated manually started gateway export
RT_GATEWAY_TOKEN instead of RT_GATEWAY_TOKEN_FILE. Never pass a key on the CLI.
Needs Python 3.10+, websockets 10–15, the test tree and crates/speech/src/piper.py.
Offline Piper only generates the fixed inputs. A loopback WebSocket relay
allows ASR and TTS only, rejecting all planner and task requests. Timings
include that hop, exclude fixture synthesis and do not measure device playback.
Each timing object uses milliseconds from the start of the paced clip. The
last input frame is scheduled one frame before the nominal end. Sent means
the helper WebSocket send returned. ASR and TTS marks are observed at the
relay before forwarding. The last matched commit includes VAD, helper queues
and local transit. Commit to final includes gateway queueing and transport.
The visible forecast always includes city detail. Six daytime highs require
the shorter spoken ranges. Any missing day, missing city or low requires full speech.
--mixed replaces the first request with one spoken mail-and-weather command.
--extended also requires one plain Chrome activation in preview. Its dispatch
may be early, and its receipt may arrive independently of the weather answer.
Mail must produce a redacted preview receipt. No approval is ever sent.
"""
import argparse
import asyncio
from functools import partial
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import secrets
import stat
import sys
import tempfile
from time import monotonic
from unittest.mock import patch

import websockets
from websockets.frames import OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT
from websockets.legacy.framing import Frame
from websockets.utils import accept_key

import heldout_voice as held
from continuous_voice import Check, SILENCE, require
from forecast import ANSWER, FORECAST, check_weather
from launch_only import LAUNCHES
from pace_context_relay import ASR, headers
from remote_action import PREVIEW as CHROME_PREVIEW, feed


VOICE = "/v1/realtime?model=voice"
PROMPTS = ("Check the weather in Texas this weekend.", "What's the weather in Texas this weekend?", "Stop now.")
MIXED = "Find the last email from Jeff and check the weather in Texas this weekend."
LONG = ("Hey can you open Chrome and go to my email|"
        "and find the last email from Jeff so I can write a response|"
        "also can you check on the weather in Texas this weekend?")
MAIL = {"kind": "gmail_search"}
PREVIEW = "Preview only. This would ask before opening a Gmail sender search in Chrome."
_, CHROME, VERIFIED = LAUNCHES["chrome"]
ACTION_FIELDS = {"type", "id", "action", "early", "status", "detail", "ms"}


def expected_speech(text):
    """Derive one permissible reading from the full, validated panel reply."""
    visible = ANSWER.fullmatch(text)
    assert visible
    days = {"Saturday": [], "Sunday": []}
    for city in visible.groups():
        periods = city.split(". ")
        if len(periods) != 2:
            return text
        for day, part in zip(days, periods):
            high = re.fullmatch(rf"{day}, (?:[a-z ]+, )?high of (-?[0-9]+)", part)
            if not high:
                return text
            days[day].append(int(high[1]))

    lines = ["Dallas, Austin and Houston weekend highs in Fahrenheit."]
    for day, highs in days.items():
        low, high = min(highs), max(highs)
        span = str(low) if low == high else f"{low} to {high}"
        lines.append(f"{day}, {span}.")
    risks = [name for name in ("storms", "rain", "wintry weather", "fog") if name + " possible" in text]
    if risks:
        names = risks[0] if len(risks) == 1 else ", ".join(risks[:-1]) + " and " + risks[-1]
        lines.append(names.capitalize() + " possible in parts.")
    return " ".join(lines)


def credentials():
    path = os.environ.get("RT_GATEWAY_TOKEN_FILE")
    token = os.environ.get("RT_GATEWAY_TOKEN", "")
    if path:
        require(not token and os.path.isabs(path), "Choose one gateway credential source.")
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            info = os.fstat(fd)
            require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                    and stat.S_IMODE(info.st_mode) in (0o400, 0o600), "Use a private gateway token file.")
            token = stream.read(4100).removesuffix(b"\n").removesuffix(b"\r").decode("ascii")
    require(re.fullmatch("[!-~]{16,4096}", token), "Missing or malformed gateway token.")
    return token


def fixtures(mixed=False, extended=False):
    prompts = (LONG if extended else MIXED, *PROMPTS[1:]) if mixed else PROMPTS
    with patch.object(held, "CASES", [held.Case("question", text) for text in prompts]):
        audio = held.piper_audio()
    # Render bounded fragments to keep the same duration cap as the rest of
    # the acoustic corpus. Join them into one paced stream with 80 ms pauses.
    return [(SILENCE * 4).join(b"".join(held.trimmed(part, audio))
                              for part in text.split("|")) for text in prompts]


class Timing:
    """Only timestamps and counts. Never retain or log transcript text."""
    def __init__(self, ws, row, pcm):
        self.ws = ws
        self.start = monotonic()
        self.times = {}
        self.count = len(pcm) // len(SILENCE)
        self.pending = None
        self.data = row["timing"] = dict(
            input_frames=0, padding_frames=0, max_send_lag_ms=0,
            asr_bytes=0, asr_partials=0, asr_commits=0, asr_finals=0,
        )
        self.stages = row["stages"] = {}
        self.mark("last_input_scheduled", self.start + (self.count - 1) * .02)

    def mark(self, key, at=None):
        now = monotonic() if at is None else at
        self.times[key] = now
        self.data[key + "_ms"] = round(1000 * (now - self.start), 2)

    def stage(self, a, b):
        self.stages[a + "_to_" + b + "_ms"] = round(1000 * (self.times[b] - self.times[a]), 2)

    async def send(self, frame):
        # Wrap the existing paced sender without changing its deadlines.
        await self.ws.send(frame)
        now = monotonic()
        i = self.data["input_frames"] + self.data["padding_frames"]
        lag = now - (self.start + i * .02)
        self.data["max_send_lag_ms"] = max(self.data["max_send_lag_ms"], round(lag * 1000, 2))
        self.data["input_frames" if i < self.count else "padding_frames"] += 1
        if i == self.count - 1:
            self.mark("last_input_sent", now)
        elif i == self.count:
            self.mark("first_padding_sent", now)

    def asr(self, event, sending, now):
        if sending:
            assert event["type"] == "input_audio_buffer.commit" and self.pending is None
            self.pending = event["segment"], now
            self.data["asr_commits"] += 1
        elif event["final"]:
            assert self.pending and event["segment"] == self.pending[0]
            # Audio::Continue also commits. Only the last completed segment
            # corresponds to the endpoint published to the controller.
            self.mark("asr_commit", self.pending[1])
            self.mark("asr_final", now)
            self.data["asr_finals"] += 1
            self.pending = None
        else:
            self.data["asr_partials"] += 1
            if event["text"].strip() and "asr_partial" not in self.times:
                self.mark("asr_partial", now)
                self.stage("asr_first_pcm", "asr_partial")

    def endpoint(self, final):
        assert not self.pending and self.data["asr_finals"] > 0
        assert self.data["input_frames"] == self.count
        self.mark("helper_final", final)
        self.stage("last_input_sent", "asr_commit")
        if "first_padding_sent" in self.times:
            self.stage("first_padding_sent", "asr_commit")
        self.stage("asr_commit", "asr_final")
        self.stage("asr_final", "helper_final")

    def output(self, voice, first):
        assert voice.first_speak is not None and voice.first_pcm is not None
        self.mark("speak", voice.first_speak)
        self.mark("gateway_pcm", voice.first_pcm)
        self.mark("helper_pcm", first)
        self.stage("helper_final", "speak")
        self.stage("speak", "gateway_pcm")
        self.stage("gateway_pcm", "helper_pcm")
        if "first_padding_sent" in self.times:
            self.stage("first_padding_sent", "helper_pcm")


class Voice:
    def __init__(self):
        self.parts = []
        self.expected = None
        self.done = self.size = self.before = 0
        self.first_speak = self.first_pcm = None
        self.digest = sha256()

    def observe(self, frame, sending):
        if frame.opcode in (OP_CLOSE, OP_PING, OP_PONG):
            return
        if sending:
            if self.first_speak is None:
                self.first_speak = monotonic()
            assert frame.opcode == OP_TEXT and len(self.parts) == self.done
            item = json.loads(frame.data)
            assert item["type"] == "speak" and 0 < len(item["text"]) <= 1024
            self.parts.append(item["text"])
            if self.expected is not None:
                assert self.expected.startswith(" ".join(self.parts))
            self.before = self.size
        elif frame.opcode == OP_BINARY:
            if self.first_pcm is None:
                self.first_pcm = monotonic()
            assert len(self.parts) > self.done and frame.data and not len(frame.data) % 2
            self.size += len(frame.data)
            self.digest.update(frame.data)
        else:
            assert frame.opcode == OP_TEXT and json.loads(frame.data)["type"] == "done"
            assert self.size > self.before and len(self.parts) == self.done + 1
            self.done += 1


class SpeechOnly:
    """The helper sees a disposable key. Never forward HTTP, redirects or arbitrary headers."""
    def __init__(self, port):
        self.port, self.token = port, credentials()
        self.key = secrets.token_hex(24)
        self.asr = self.rejected = 0
        self.timing = None
        self.voices = []
        self.handlers = set()

    async def pump(self, reader, writer, sending, voice):
        while True:
            frame = await Frame.read(reader.readexactly, mask=sending, max_size=4 * 1024 * 1024)
            assert frame.fin
            if voice:
                voice.observe(frame, sending)
            elif frame.opcode == OP_BINARY and sending:
                if not self.timing.data["asr_bytes"]:
                    self.timing.mark("asr_first_pcm")
                self.timing.data["asr_bytes"] += len(frame.data)
            elif frame.opcode == OP_TEXT:
                at = monotonic()
                event = json.loads(frame.data)
                if not (sending and event["type"] == "session.update"):
                    self.timing.asr(event, sending, at)
            frame.write(writer.write, mask=sending)
            await writer.drain()
            if frame.opcode == OP_CLOSE:
                return

    async def serve(self, reader, writer):
        task = asyncio.current_task()
        self.handlers.add(task)
        dest, jobs = None, []
        try:
            request, fields = await headers(reader)
            assert fields.get_all("Authorization") == ["Bearer " + self.key]
            assert request in (f"GET {ASR} HTTP/1.1", f"GET {VOICE} HTTP/1.1")
            key = fields["Sec-WebSocket-Key"]
            assert re.fullmatch(r"[A-Za-z0-9+/]{22}==", key)
            voice = None
            if request == f"GET {ASR} HTTP/1.1":
                self.asr += 1
                assert self.asr == 1
            else:
                voice = Voice()
                self.voices.append(voice)
            source, dest = await asyncio.open_connection("127.0.0.1", self.port)
            dest.write((f"{request}\r\nHost: 127.0.0.1:{self.port}\r\n"
                        f"Authorization: Bearer {self.token}\r\nUpgrade: websocket\r\n"
                        f"Connection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n").encode())
            await dest.drain()
            line, response = await headers(source)
            accepted = accept_key(key)
            assert line.startswith("HTTP/1.1 101 ") and response["Sec-WebSocket-Accept"] == accepted
            assert "Sec-WebSocket-Extensions" not in response
            writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                          f"Connection: Upgrade\r\nSec-WebSocket-Accept: {accepted}\r\n\r\n").encode())
            await writer.drain()
            jobs = [asyncio.create_task(self.pump(reader, dest, True, voice)),
                    asyncio.create_task(self.pump(source, writer, False, voice))]
            await asyncio.wait(jobs, return_when=asyncio.FIRST_COMPLETED)
        except (ConnectionError, asyncio.IncompleteReadError):
            pass  # A new onset aborts the old synthesis socket.
        except Exception:
            self.rejected += 1
        finally:
            writer.close()
            if dest:
                dest.close()
            for job in jobs:
                job.cancel()
            for result in await asyncio.gather(*jobs, return_exceptions=True):
                if isinstance(result, Exception) and not isinstance(result, (ConnectionError, asyncio.IncompleteReadError)):
                    self.rejected += 1
            self.handlers.discard(task)


def ms(start):
    return round(1000 * (monotonic() - start), 2)


async def send(ws, **item):
    assert item["type"] in ("auth", "tts", "mic", "heartbeat")
    await ws.send(json.dumps(item))


class ChromeTrace:
    """Check one independent activation without changing mail or forecast order."""
    def __init__(self, timing, row, live):
        self.start, self.row, self.live = timing.start, row, live
        self.ident = None
        self.previous = None
        self.growth = False
        self.done = False

    def observe(self, text):
        # Independent check on the public words audible in this specific
        # fixture. The same search followed by a name adds no evidence.
        words = " ".join(re.findall("[a-z]+", text.lower()))
        before, marker, _ = (words + " ").partition(" from ")
        key = before.rstrip() + (" from" if marker else "")
        intro = re.match(
            r"(?:(?:hey|hi|ok|okay) )?(?:(?:can|could|would|will) you )?"
            r"open (?:google )?chrome and go to my (?:email|mail|gmail)\b", key)
        tail = key[intro.end():].strip() if intro else ""
        valid = intro and (not tail or any(f"and find the last {noun} from ".startswith(tail + " ")
                                           for noun in ("email", "e mail", "mail", "message")))
        self.growth = bool(valid and "last" in tail.split() and self.previous
                           and key.startswith(self.previous + " "))
        self.previous = key if valid else None

    def consume(self, item):
        # No unreviewed fields, reused IDs or sender names in other receipts.
        ident = item["id"]
        require(set(item) == ACTION_FIELDS and type(ident) is int and 0 < ident < 2**53
                and type(item["ms"]) is int and item["ms"] >= 0
                and "jeff" not in item["detail"].lower(), "Invalid extended action receipt.")
        if item["action"] != CHROME:
            require(self.ident is not None and ident != self.ident and "final_ms" in self.row,
                    "Missing Chrome activation, premature action or reused ID.")
            return False
        at = ms(self.start)
        if item["status"] == "running":
            early = "final_ms" not in self.row
            require(self.ident is None and item["early"] is early and item["detail"] == ""
                    and (not early or self.growth), "Unexpected Chrome dispatch.")
            self.ident = ident
            self.row.update(chrome_running_ms=at, chrome_early=early)
        else:
            require(not self.done and ident == self.ident and item["status"] == "done"
                    and item["early"] is self.row["chrome_early"]
                    and (item["detail"] in VERIFIED if self.live else item["detail"] == CHROME_PREVIEW),
                    "Unverified or duplicate Chrome activation.")
            self.done = True
            self.row.update(chrome_done_ms=at, chrome_preview=not self.live)
        return True

    def finish(self):
        require(self.done, "Missing Chrome receipt.")
        row = self.row
        row.update(chrome_before_final_ms=round(row["final_ms"] - row["chrome_running_ms"], 2),
                   chrome_done_before_final_ms=round(row["final_ms"] - row["chrome_done_ms"], 2),
                   chrome_before_input_end_ms=round(row["timing"]["last_input_sent_ms"]
                                                    - row["chrome_running_ms"], 2))


async def receive(ws, row, chrome=None):
    while True:
        raw = await ws.recv()
        if isinstance(raw, bytes):
            assert raw and len(raw) % 2 == 0
            return raw
        item = json.loads(raw)
        kind = item["type"]
        if kind == "tasks":
            assert item["items"] == []
        elif kind == "preview":
            assert item["actions"] == []
        elif kind == "metric":
            if item["label"] == "Model start":
                row["model_starts"] += 1
                raise Check("Unexpected planner start.")
        else:
            if kind == "action":
                if chrome and chrome.consume(item):
                    continue
                require(item["early"] is False, "Unexpected early action in forecast request.")
                if item["action"] != FORECAST:
                    if chrome and chrome.live:
                        require(item["action"] == dict(MAIL, text="From: Jeff") and item["status"] == "approval"
                                and all(word in item["detail"] for word in
                                        ("mail.google.com", "Chrome", "history", "No message")),
                                "Missing explicit Gmail review.")
                    else:
                        require(row.get("mixed") and item["action"] == MAIL and item["status"] == "done"
                                and item["detail"] == PREVIEW and "jeff" not in raw.lower()
                                and set(item) == ACTION_FIELDS, "Unexpected action or unredacted mail receipt.")
            require(kind not in ("error", "speech_link"), "Speech or gateway failure.")
            return item


async def expect(ws, row, kind, *, chrome=None, **fields):
    event = await receive(ws, row, chrome)
    require(isinstance(event, dict) and event["type"] == kind and fields.items() <= event.items(),
            "Unexpected event while waiting for " + kind + ".")
    return event


async def hear(ws, row, pcm, timing, *, chrome=None):
    start = timing.start
    sender = asyncio.create_task(feed(timing, pcm + SILENCE * 60, start))
    try:
        await expect(ws, row, "clear_audio")
        await expect(ws, row, "state", state="hearing")
        row["hearing_ms"] = ms(start)
        while True:
            item = await expect(ws, row, "transcript", chrome=chrome)
            if item["final"]:
                final = monotonic()
                row["final_ms"] = ms(start)
                timing.endpoint(final)
                words = re.findall("[a-z]+", item["text"].lower())
                row["recognized"] = ("weather" in words and "texas" in words
                                     and words[-2:] == ["this", "weekend"])
                if row.get("mixed"):
                    expected_request = (
                        r"\bopen (?:google )?chrome and go to my e ?mail and find the last e ?mail "
                        r"from jeff so i can write a response also can you check on the weather\b"
                        if row.get("extended") else
                        r"\bfind the last e ?mail from jeff and (?:also )?check the weather\b"
                    )
                    row["mail_recognized"] = bool(re.search(expected_request, " ".join(words)))
                    require(row["mail_recognized"], "Missing synthetic sender or connector.")
                require(row["recognized"] and "partial_ms" in row, "Missing partial or forecast intent.")
                require(row["final_ms"] >= len(pcm) / 48 - 20, "Premature utterance boundary.")
                return final
            if item["text"].strip():
                row.setdefault("partial_ms", ms(start))
            if chrome:
                chrome.observe(item["text"])
    finally:
        sender.cancel()
        outcome, = await asyncio.gather(sender, return_exceptions=True)
        if isinstance(outcome, Exception):
            raise outcome


async def spoken_forecast(ws, relay, row, pcm, index, *, live=False):
    """Only a separate launch-only caller may request a still-pending review ID."""
    require(type(live) is bool and (not live or row.get("extended") is True)
            and (not row.get("extended") or (row.get("mixed") is True and index == 0)),
            "Unexpected forecast test mode.")
    row.update(input_sha256=sha256(pcm).hexdigest(), input_ms=len(pcm) // 48)
    relay.timing = timing = Timing(ws, row, pcm)
    chrome = ChromeTrace(timing, row, live) if row.get("extended") else None
    packet = partial(expect, ws, row, chrome=chrome)
    final = await hear(ws, row, pcm, timing, chrome=chrome)
    await packet("state", state="thinking")
    if row.get("mixed"):
        if live:
            mail = await packet("action", action=dict(MAIL, text="From: Jeff"), status="approval")
            row["mail_approval"] = True
        else:
            mail = await packet("action", action=MAIL, status="done", detail=PREVIEW)
            row["mail_preview"] = True
        assert type(mail["id"]) is int and mail["id"] > 0
        row["final_to_mail_ms"] = ms(final)
    started = await packet("action", action=FORECAST, status="running")
    if row.get("mixed"):
        assert started["id"] != mail["id"]
    row["final_to_running_ms"] = ms(final)
    result = await packet("action", action=FORECAST, id=started["id"])
    assert type(result["ms"]) is int and result["ms"] >= 0
    row["lookup_ms"] = result["ms"]
    require(result["status"] == "done" and "National Weather Service" in result["detail"],
            "No verified weather data.")
    reply = await packet("reply", final=False)
    timing.mark("helper_text")
    row["final_to_text_ms"] = ms(final)
    text = reply["text"]
    row.update(check_weather(text))
    spoken = expected_speech(text)
    row["summary"] = spoken != text
    answer = await packet("reply", final=True, text=text)
    assert not answer.get("interrupted")
    await packet("state", state="listening")
    received, digest, audible = 0, sha256(), False
    while True:
        try:
            chunk = await asyncio.wait_for(receive(ws, row, chrome), 0.1)
        except asyncio.TimeoutError:
            if not received:
                continue
        else:
            assert isinstance(chunk, bytes)
            now = monotonic()
            arrived = round(1000 * (now - final), 2)
            if not received:
                timing.output(relay.voices[index], now)
                timing.stage("helper_text", "speak")
            row.setdefault("final_to_pcm_ms", arrived)
            row["final_to_last_pcm_ms"] = arrived
            timing.data["helper_pcm_packets"] = timing.data.get("helper_pcm_packets", 0) + 1
            received += len(chunk)
            digest.update(chunk)
            audible = audible or max(memoryview(chunk).cast("h")) > 120
            if audible and "audible_chunk" not in timing.times:
                timing.mark("audible_chunk", now)
                timing.stage("helper_pcm", "audible_chunk")
        voice = relay.voices[index]
        voice.expected = spoken
        phrases = " ".join(voice.parts)
        require(phrases and spoken.startswith(phrases), "Speech differs from the expected forecast.")
        row["delivered_audio_ms"] = round(received / 48, 2)
        if index == 1:
            # The second turn is intentionally interrupted, never counted as
            # a complete spoken answer.
            if audible:
                row["before_stop_audio_ms"] = row.pop("delivered_audio_ms")
                row.pop("final_to_last_pcm_ms")
                return
            continue
        if (voice.done == len(voice.parts) and phrases == spoken and voice.size == received
                and (not chrome or chrome.done)):
            assert digest.digest() == voice.digest.digest() and received >= 48000 and audible
            row["complete_phrases"] = voice.done
            if chrome:
                chrome.finish()
            return mail["id"] if live else None


async def interrupt(ws, row, pcm, relay):
    relay.timing = timing = Timing(ws, row, pcm)
    start = timing.start
    row["input_sha256"] = sha256(pcm).hexdigest()
    sender = asyncio.create_task(feed(timing, pcm + SILENCE * 60, start))
    timing.data["pcm_before_clear_bytes"] = 0
    try:
        while True:
            packet = await receive(ws, row)
            if not isinstance(packet, bytes):
                require(packet["type"] == "clear_audio", "Missing barge-in clear.")
                break
            timing.data["pcm_before_clear_bytes"] += len(packet)
        row["barge_clear_ms"] = ms(start)
        await expect(ws, row, "state", state="hearing")
        matched = None
        while True:
            item = await receive(ws, row)
            require(isinstance(item, dict), "Audio after barge-in.")
            if item["type"] == "transcript":
                matched = item["text"].strip().lower().rstrip(".,!?")
                if matched in ("stop", "stop now"):
                    timing.mark("stop_match")
            elif item["type"] == "state":
                assert item["state"] == "thinking"
            else:
                require(matched in ("stop", "stop now") and item["type"] == "mic" and item["enabled"] is False
                        and item["reason"] == "spoken_stop" and item["phrase"] == matched,
                        "Spoken Stop was not confirmed.")
                row["mic_off_ms"] = ms(start)
                timing.mark("mic_off")
                timing.stage("stop_match", "mic_off")
                break
        sender.cancel()
        await expect(ws, row, "clear_audio")
        row["stop_clear_ms"] = ms(start)
        timing.mark("stop_clear")
        timing.stage("stop_match", "stop_clear")
    finally:
        sender.cancel()
        outcome, = await asyncio.gather(sender, return_exceptions=True)
        if isinstance(outcome, Exception):
            raise outcome
    await expect(ws, row, "state", state="idle")
    await send(ws, type="heartbeat", id=1)
    await expect(ws, row, "heartbeat", id=1)
    row["confirmed"] = True


async def session(app, relay, clips, report):
    line = await asyncio.wait_for(app.stdout.readline(), 6)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:[1-9][0-9]{0,4})/#token=([A-Za-z0-9]{32,128})\n", line)
    require(link, "Missing preview helper link.")
    origin, token = (part.decode("ascii") for part in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await send(ws, type="auth", token=token)
        await expect(ws, report, "ready", live=False, limited=False, remote=True, server_tasks=False,
                     model="loopback", agent=True, voice=True, local_asr=False, tts=True)
        await send(ws, type="tts", enabled=True)
        await send(ws, type="mic", enabled=True)
        await expect(ws, report, "mic", enabled=True)
        await expect(ws, report, "state", state="listening")
        for index, key in enumerate(("cold", "repeat")):
            report[key] = {"model_starts": 0}
            if index == 0 and report.get("mixed"):
                report[key]["mixed"] = True
                if report.get("extended"):
                    report[key]["extended"] = True
            await asyncio.wait_for(spoken_forecast(ws, relay, report[key], clips[index], index), 22)
        report["stop"] = {"model_starts": 0}
        await asyncio.wait_for(interrupt(ws, report["stop"], clips[2], relay), 8)


async def run(args, report):
    asyncio.get_running_loop().set_exception_handler(lambda *_: None)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    relay = SpeechOnly(args.port)
    clips = fixtures(args.mixed or args.extended, args.extended)
    server = await asyncio.start_server(relay.serve, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    with tempfile.TemporaryDirectory() as home:
        async with server:
            env = dict(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"), RT_REMOTE_MODEL="loopback",
                       RT_REMOTE_BASE_URL=f"http://127.0.0.1:{port}/v1", RT_REMOTE_API_KEY=relay.key)
            app = await asyncio.create_subprocess_exec(
                args.binary.resolve(strict=True), "--launcher", env=env, cwd=home,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
            try:
                await session(app, relay, clips, report)
            finally:
                app.stdin.close()
                try:
                    await asyncio.wait_for(app.wait(), 4)
                finally:
                    if app.returncode is None:
                        app.kill()
                        await app.wait()
            assert app.returncode == 0
    await asyncio.wait_for(asyncio.gather(*relay.handlers), 3)
    assert relay.rejected == 0 and relay.asr == 1 and len([v for v in relay.voices if v.parts]) == 2


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    parser.add_argument("--port", type=int, default=9041)
    parser.add_argument("--live-weather", action="store_true", required=True)
    parser.add_argument("--mixed", action="store_true", help="Require a redacted mail preview before the first forecast.")
    parser.add_argument("--extended", action="store_true", help="Use the longer Chrome, sender and weekend request in preview.")
    args = parser.parse_args()
    if not __debug__ or sys.platform != "linux" or not 1 <= args.port <= 65535:
        parser.error("Use Linux, assertions enabled and a valid loopback gateway port.")
    report = {"model_starts": 0}
    if args.mixed or args.extended:
        report["mixed"] = True
    if args.extended:
        report["extended"] = True
    try:
        asyncio.run(run(args, report))
    except (Exception, KeyboardInterrupt) as exc:
        report["reason"] = str(exc) if isinstance(exc, Check) else "Voice forecast probe failed."
        frame = exc.__traceback__
        while frame:
            if frame.tb_frame.f_code.co_filename == __file__:
                report["failed_line"] = frame.tb_lineno
            frame = frame.tb_next
        print(json.dumps(dict(report, passed=False)))
        return 1
    print(json.dumps(dict(report, passed=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
