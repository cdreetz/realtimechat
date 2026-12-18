"""Paced prompt-held-out preview. Use the same local models as continuous_voice.py,
or pass --remote with RT_REMOTE_BASE_URL=http://127.0.0.1:PORT/v1,
RT_REMOTE_MODEL and RT_REMOTE_API_KEY for a private gateway or SSH tunnel.
No scoring targets are sent to the app. Run both binaries with the same voice
environment. Compare corpus and per-turn audio hashes before comparing latency.
The default fixture voice is eSpeak. --voice piper only changes input synthesis.
Every dispatched action counts, including withdrawn early work. The completed
previews must also match exactly. Correction cue diagnostics do not affect scores.
"""
import argparse
import ast
import asyncio
from collections import Counter
from dataclasses import dataclass, field
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
from time import monotonic

import websockets

import continuous_voice as cv
from continuous_voice import Check, ms, report, require
from score_voice import classify, stop, words


@dataclass(frozen=True)
class Case:
    kind: str
    text: str
    target: str = ""
    actions: tuple = ()
    # A vertical bar marks an audible restart inside one sentence. The second
    # fragment is synthesized separately so its actual send time is known.
    gap: int = 0


CASES = (
    Case("question", "My workshop starts on Friday so what day should I mark?", "friday"),
    Case("follow", "Which day comes right after that?", "saturday"),
    Case("question", "Which city is home to the Eiffel Tower?", "paris"),
    Case("follow", "Which country is that city in?", "france"),
    Case("restart", "Tell me about the history of the railways across northern Europe."),
    Case("question", "I need a ticket to Berlin|sorry I meant Tokyo so where am I going?", "tokyo", gap=6),
    Case("follow", "What country is it in?", "japan"),
    Case("question", "What is the last month of the year?", "december"),
    Case("follow", "Which month immediately precedes it?", "november"),
    Case("question", "Our lunch is on Tuesday|actually make that Sunday so which day is lunch?", "sunday", gap=9),
    Case("follow", "Which day comes just before that?", "saturday"),
    Case("restart", "Could you help me plan a garden with flowers for every season?"),
    Case("question", "I want to visit the Colosseum, which city is it in?", "rome"),
    Case("follow", "Which country has that capital?", "italy"),
    Case("negative", "My coworker told me to launch the calculator."),
    Case("negative", "I nearly forgot how to move the browser window."),
    Case("revision", "Move the editor window to the left|actually put it on the right",
         actions=("snap_window.editor.right",), gap=5),
    Case("revision", "Snap the browser window to the right|actually move it to the left half",
         actions=("snap_window.browser.left",), gap=9),
    Case("revision", "Please put the calculator on the left|actually maximize it",
         actions=("snap_window.calculator.maximize",), gap=12),
    Case("revision", "Open the editor and move it to the right|actually snap it to the left",
         actions=("open_app.editor", "snap_window.editor.left"), gap=7),
    Case("revision", "Please launch the browser and move it to the left|actually move it to the right",
         actions=("open_app.browser", "snap_window.browser.right"), gap=11),
)

LABELS = [set(line.split()) for line in (
    "monday tuesday wednesday thursday friday saturday sunday",
    "january february march april may june july august september october november december",
    "paris rome tokyo berlin london madrid vienna",
    "france italy japan germany spain austria england",
)]


def answer_ok(text, expected):
    """Conservative lexical check. Reject contradictory answers and negations."""
    tokens = set(words(text))
    domain = next(group for group in LABELS if expected in group)
    return tokens & domain == {expected} and not tokens & {"not", "never", "no", "isn", "wasn"}


def correction_evidence(case, transcript):
    """Look for the spoken marker and the revised answer/layout after it."""
    _, split, revision = case.text.partition("|")
    if not split:
        return None
    marker = words(revision)[0]
    target = case.target or case.actions[-1].split(".")[-1]
    heard = words(transcript)
    present = marker in heard
    return dict(marker=marker, target=target, marker_heard=present,
                target_after_marker=present and target in heard[heard.index(marker) + 1:])


def synthetic_answer(text):
    """Opt-in, bounded plain prose from the fixed synthetic questions only."""
    text = " ".join(text.split())
    # Suppress entire replies containing paths, URLs or credential-like content.
    # Never serialize raw server diagnostics, prompts, endpoints or launch tokens.
    if (not re.fullmatch(r"""[A-Za-z0-9 .,'’"“”!?;()…*–—-]*""", text)
            or re.search(r"(?i)\b(?:api|bearer|authorization|key|token|password|secret|credential|sk)\b"
                         r"|[a-z0-9]{22,}|\d{5,}", text)):
        return "[omitted]"
    return text[:360]


def normalized(text):
    text = re.sub(r"\b(?:editor|browser|calculator|notes|files|terminal|finder)\b",
                  "appslot", text.casefold().replace("@", "appslot"))
    return tuple(w for w in words(text) if w not in {"please", "the", "a", "my"})


def check_holdout():
    """Reject whole-prompt overlap after normalization, including app slots."""
    root = Path(__file__).resolve().parents[1]
    engine = root / "crates/engine"
    seen = set()
    for name in ("intent-train.tsv", "intent-eval.tsv"):
        for line in (engine / "data" / name).read_text().splitlines():
            if line and not line.startswith("#"):
                seen.add(normalized(line.split("\t")[-1]))
    for path in [engine / "voice_eval.py", *(root / "tests" / name for name in
                 ("continuous_voice.py", "voice_profiles.py", "long_turn.py", "voice_cancel.py"))]:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                seen.add(normalized(node.value))
    for name in ("acoustic-replay", "acoustic-final", "acoustic-small", "voice-replay",
                 "conversation-traces", "conversations-0", "conversations-18"):
        for line in (root / "docs" / (name + ".jsonl")).read_text().splitlines():
            if line.strip():
                seen.add(normalized(json.loads(line).get("reference", "")))
    for i, case in enumerate(CASES, 1):
        key = normalized(case.text)
        require(key and key not in seen, f"fixture overlap at turn {i}")
        seen.add(key)


def piper_audio():
    """Render every prompt fragment in one offline worker before launching the app."""
    from piper_latency import SCRIPT

    python = Path(os.getenv("RT_PIPER_PYTHON", ""))
    model = Path(os.getenv("RT_PIPER_MODEL", ""))
    require(python.is_absolute() and python.is_file(), "set an absolute RT_PIPER_PYTHON")
    require(model.is_absolute() and model.is_file() and Path(str(model) + ".json").is_file(),
            "set an absolute RT_PIPER_MODEL with adjacent JSON config")
    phrases = dict.fromkeys(piece for case in CASES for piece in case.text.split("|"))
    payload = bytearray()
    for text in phrases:
        data = text.encode()
        payload.extend(struct.pack("<I", len(data)) + data)

    # Use the production Piper worker's native ONNX session and resampler to
    # produce 24 kHz s16le. Seed this fixture process only. Always compare hashes
    # since different ORT builds and voices may still produce different audio.
    script = "import onnxruntime as ort\nort.set_seed(42)\n" + SCRIPT
    result = subprocess.run([str(python), "-I", "-u", "-c", script, str(model), "4"],
                            input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            timeout=60, env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    require(result.returncode == 0, "Piper fixture synthesis failed")
    stream = BytesIO(result.stdout)
    require(stream.read(8) == b"RTPIPER1", "missing Piper fixture readiness marker")
    for text in phrases:
        pcm = bytearray()
        while True:
            header = stream.read(4)
            require(len(header) == 4, "incomplete Piper fixture header")
            size, = struct.unpack("<I", header)
            if not size:
                break
            require(not size % 2 and len(pcm) + size <= 6 * 48000, "invalid Piper fixture length")
            packet = stream.read(size)
            require(len(packet) == size, "incomplete Piper fixture audio")
            pcm.extend(packet)
        require(len(pcm) >= cv.FRAME, "empty Piper fixture")
        pcm.extend(bytes(-len(pcm) % cv.FRAME))
        phrases[text] = [bytes(pcm[i:i + cv.FRAME]) for i in range(0, len(pcm), cv.FRAME)]
    require(not stream.read(1), "unexpected extra Piper fixture audio")
    return phrases.__getitem__


def trimmed(text, audio):
    frames = audio(text)
    active = [i for i, frame in enumerate(frames)
              if max(map(abs, struct.unpack("<480h", frame))) > 120]
    require(active, "silent fixture")
    return frames[max(active[0] - 1, 0):active[-1] + 2]


def synthesize(case, audio=cv.audio):
    left, sep, right = case.text.partition("|")
    frames = trimmed(left, audio)
    if case.kind == "restart":
        require(len(frames) > 100, "restart fixture too short")
        return frames[:75], None
    if not sep:
        return frames, None
    frames += [cv.SILENCE] * case.gap
    return frames + trimmed(right, audio), len(frames)


@dataclass
class Trial(cv.Turn):
    parts: list = field(default_factory=list)
    requests: list = field(default_factory=list)
    pending: dict = field(default_factory=dict)
    completed: list = field(default_factory=list)
    cancelled: list = field(default_factory=list)
    latest: str = ""
    correction: float = 0
    audio_hash: str = ""
    fixture_frames: int = 0
    sent: int = 0
    max_late_ms: float = 0

    def ready(self):
        if self.prompt == "restart":
            return bool(self.transcript)
        return self.final and self.finished and self.size >= 9600 and not self.pending


class Harness(cv.Probe):
    def __init__(self, ws, pid, show_answers=False, remote=False):
        super().__init__(ws, pid, workers=False, remote=remote)
        self.show_answers = show_answers
        self.seen = set()
        self.current = self.mic_failure = None
        self.counts = Counter(mic_starts=0, stops=0, mic_on=0, mic_off=0,
                              clear_audio=0, partials=0, finals=0, frames_sent=0,
                              completed_actions=0, cancelled_actions=0)

    def failure(self):
        # Before clear_audio the previous reply may still be active while
        # current is already feeding the next fixture. Record both boundaries.
        turn = self.active or self.pending or self.current
        if self.mic_failure and self.mic_failure != "partial_false_stop":
            turn = self.current or turn
        fields = dict(failed_turn=turn.number if turn else None, mic_failure=self.mic_failure,
                      counts=dict(self.counts), completed=len(self.rows),
                      unscored=len(CASES) - len(self.rows),
                      prior_misses=[r["turn"] for r in self.rows if not r["hit"]],
                      active_turn=self.active.number if self.active else None,
                      pending_turn=self.pending.number if self.pending else None,
                      sending_turn=self.current.number if self.current else None)
        if turn:
            case = CASES[turn.number - 1]
            fields.update(kind=turn.prompt, reference=case.text.replace("|", " "),
                          pcm_sha256=turn.audio_hash, partials=len(turn.parts), heard=turn.heard,
                          requests=turn.requests, final=bool(turn.final), token=bool(turn.token),
                          planner_attempts=len(turn.starts), pcm_bytes=turn.size,
                          frames_sent=turn.sent, fixture_frames=turn.fixture_frames,
                          max_late_ms=round(turn.max_late_ms, 2),
                          elapsed_ms=ms(turn.started, monotonic()))
            if self.show_answers and case.target and turn.answer:
                fields["synthetic_answer"] = synthetic_answer(turn.answer)
        report(**fields)

    def update(self, raw):
        if isinstance(raw, bytes):
            return super().update(raw)
        event = json.loads(raw)
        turn = self.active
        now = monotonic()
        if event["type"] == "mic":
            enabled = event["enabled"]
            self.counts["mic_on" if enabled else "mic_off"] += 1
            if enabled == self.mic or (not enabled and not self.stopping):
                self.mic_failure = "unexpected_restart" if enabled else "unexpected_off"
                if (not enabled and turn and not turn.final and turn.parts
                        and stop(turn.parts[-1][1])):
                    # The engine honors a standalone stop even on a partial.
                    # None of these fixtures asks for it. Never retry that input.
                    self.mic_failure = "partial_false_stop"
                    raise Check("microphone stopped after false stop partial")
                raise Check("unexpected microphone restart or loss")
        elif event["type"] == "clear_audio":
            self.counts["clear_audio"] += 1
        elif event["type"] == "transcript":
            self.counts["finals" if event["final"] else "partials"] += 1
            if turn:
                turn.latest = event["text"]
        if event["type"] == "action":
            require(turn, "action outside a turn")
            ident, status = event.get("id"), event.get("status")
            action, early = event.get("action"), event.get("early")
            require(type(ident) is int and ident > 0 and type(early) is bool
                    and isinstance(action, dict), "invalid action metadata")
            if status == "running":
                require(ident not in self.seen, "duplicate running event")
                fields = {"open_app": {"kind", "app"}, "focus_app": {"kind", "app"},
                          "snap_window": {"kind", "app", "layout"}, "describe_desktop": {"kind"}}
                require(all(isinstance(v, str) and v.isidentifier() for v in action.values())
                        and action.keys() == fields.get(action.get("kind")), "unexpected action payload")
                self.seen.add(ident)
                label = ".".join(action[k] for k in ("kind", "app", "layout") if k in action)
                request = dict(id=ident, label=label, at_ms=ms(turn.started, now), early=early,
                               before_revision=not turn.correction, status=status)
                cue = correction_evidence(CASES[turn.number - 1], turn.latest)
                if cue:
                    request["target_after_marker"] = bool(turn.correction) and cue["target_after_marker"]
                turn.requests.append(request)
                turn.pending[ident] = (action, request)
            else:
                require(status in ("done", "cancelled") and ident in turn.pending,
                        "unexpected action lifecycle")
                original, request = turn.pending[ident]
                require(original == action and early is request["early"], "mismatched action metadata")
                if status == "done":
                    require(event.get("detail") == "Preview only. No desktop changes.",
                            "missing action preview confirmation")
                    turn.completed.append(request["label"])
                    self.counts["completed_actions"] += 1
                else:
                    require(early, "cancelled a committed action")
                    turn.cancelled.append(request["label"])
                    self.counts["cancelled_actions"] += 1
                request.update(status=status, terminal_ms=ms(turn.started, now))
                del turn.pending[ident]
            return
        if turn and turn.prompt == "revision" and event.get("label") == "Model start":
            # A corrected command may require a tool follow-up after a preview.
            require(len(turn.starts) < 7, "excess planner rounds")
            turn.starts.append(now)
            turn.speculative += int(not turn.final)
            return
        if event["type"] == "transcript" and turn and not event["final"]:
            turn.parts.append([ms(turn.started, now), event["text"]])
        super().update(raw)

    def finish(self, when):
        turn = self.active
        if not turn:
            return
        case = CASES[turn.number - 1]
        require(turn.ready() and turn.fixture_end, "premature segmentation or incomplete response")
        actions = [item["label"] for item in turn.requests]
        row = dict(turn=turn.number, kind=case.kind, reference=case.text.replace("|", " "),
                   pcm_sha256=turn.audio_hash, heard=[turn.heard] if turn.final else [],
                   partials=turn.parts, expected=list(case.actions), actions=actions,
                   completed_actions=turn.completed, cancelled_actions=turn.cancelled,
                   early=any(item["early"] for item in turn.requests), requests=turn.requests,
                   revision_ms=ms(turn.started, turn.correction), planner_attempts=len(turn.starts),
                   planner_starts_ms=[ms(turn.started, start) for start in turn.starts],
                   speculative_attempts=turn.speculative, final_ms=ms(turn.started, turn.final),
                   final_to_token_ms=ms(turn.final, turn.token), final_to_pcm_ms=ms(turn.final, turn.pcm))
        if case.kind == "restart":
            row.update(hit=not (turn.final or turn.token or actions or turn.size),
                       stop_to_clear_ms=ms(turn.fixture_end, when))
        else:
            _, outcome, transcript = classify(row)
            _, preview_outcome, _ = classify({**row, "actions": turn.completed})
            row["preview_outcome"] = preview_outcome
            cue = correction_evidence(case, turn.latest)
            if cue:
                row["correction_cue"] = cue
            hit = outcome == ("complete" if case.actions else "quiet")
            hit &= turn.completed == list(case.actions)
            if case.actions:
                # Even the correct new placement cannot be requested before
                # the revised audio arrives. A shared launch prefix is allowed.
                hit &= not any(item["before_revision"] and item["label"].startswith("snap_window.")
                               for item in turn.requests)
            if case.target:
                tokens = set(words(turn.answer))
                domain = next(group for group in LABELS if case.target in group)
                row.update(expected_answer=case.target, answer_labels=sorted(tokens & domain),
                           answer_negated=bool(tokens & {"not", "never", "no", "isn", "wasn"}))
                if self.show_answers:
                    row["synthetic_answer"] = synthetic_answer(turn.answer)
                hit &= bool(turn.starts) and answer_ok(turn.answer, case.target)
                row["answer_hit"] = hit
                if case.kind == "follow":
                    row["previous_hit"] = self.rows[-1]["hit"]
                    hit &= self.rows[-1]["kind"] == "question" and self.rows[-1]["hit"]
                if not actions and turn.starts:
                    require(turn.speculative <= 2 and len(turn.starts) - turn.speculative in (0, 1),
                            "unexpected conversational attempts")
                    reused = len(turn.starts) == turn.speculative
                    row.update(plan_reused=reused,
                               reuse_lead_ms=ms(turn.starts[-1], turn.final) if reused else None)
            row.update(hit=hit, outcome=outcome, transcript=transcript)
        self.rows.append(row)
        report(**row)
        self.active = None

    async def switch(self, enabled):
        self.stopping, self.stopped = not enabled, False
        self.counts["mic_starts" if enabled else "stops"] += 1
        if enabled:
            await self.send(type="mic", enabled=True)
        else:
            await self.send(type="stop")
        deadline = monotonic() + 3
        while self.mic != enabled or (not enabled and not self.stopped):
            if monotonic() >= deadline:
                self.mic_failure = "start_timeout" if enabled else "stop_timeout"
                raise Check("missing microphone or stop acknowledgment")
            await asyncio.sleep(.01)

    async def drive(self, fixtures, turns):
        await self.send(type="tts", enabled=True)
        tick = monotonic()
        for index, (frames, split) in enumerate(fixtures):
            case = CASES[index]
            turn = Trial(index + 1, case.kind, 0, audio_hash=sha256(b"".join(frames)).hexdigest(),
                         fixture_frames=len(frames))
            self.current = turn
            if index == 0 or CASES[index - 1].kind == "restart":
                require(not self.mic, "microphone still on at planned restart")
                await self.switch(True)
                tick = monotonic()
            require(self.mic, "microphone unavailable between turns")
            # Preserve the 20 ms cadence across consecutive turns on one mic.
            self.pending = turn
            offset = 0
            while offset < len(frames) or not turn.ready():
                await asyncio.sleep(max(0, tick - monotonic()))
                now = monotonic()
                turn.started = turn.started or now
                turn.max_late_ms = max(turn.max_late_ms, (now - tick) * 1000)
                require(now - tick < .25, "fixture input scheduling overrun")
                require(now - turn.started < 18, "fixture turn timeout")
                if split == offset:
                    turn.correction = now
                await self.ws.send(frames[offset] if offset < len(frames) else cv.SILENCE)
                offset += 1
                turn.sent = offset
                self.counts["frames_sent"] += 1
                tick = max(tick + .02, now)
            turn.fixture_end = monotonic()
            if case.kind == "restart":
                await self.switch(False)
        await self.switch(False)
        require(len(self.rows) == turns, "missing trials")


def summarize(rows, counts, remote=False):
    dialog = [r for r in rows if r["kind"] in ("question", "follow")]
    eligible = [r for r in dialog if "plan_reused" in r]
    attempts = sum(r["planner_attempts"] for r in eligible)
    reused = sum(r["plan_reused"] for r in eligible)
    passed = Counter(r["kind"] for r in rows if r["hit"])
    totals = Counter(r["kind"] for r in rows)
    failures = [r["turn"] for r in rows if not r["hit"]]
    report(summary=True, turns=len(rows), failed_turns=failures, counts=dict(counts),
           scores={k: [passed[k], v] for k, v in totals.items()},
           follow_answers=sum(r.get("answer_hit", False) for r in dialog if r["kind"] == "follow"),
           revision_outcomes=dict(Counter(r["outcome"] for r in rows if r["kind"] == "revision")),
           preview_outcomes=dict(Counter(r["preview_outcome"] for r in rows if r["kind"] == "revision")),
           missing_correction_evidence=[r["turn"] for r in rows
                                        if "correction_cue" in r and not r["correction_cue"]["target_after_marker"]],
           planner=dict(eligible=len(eligible), attempts=attempts, reused=reused,
                        discarded=attempts - len(eligible)),
           final_to_token_ms=cv.distribution(dialog, "final_to_token_ms"),
           final_to_pcm_ms=cv.distribution(dialog, "final_to_pcm_ms"),
           **({"remote": True} if remote else {}))
    require(not failures, "held-out quality miss")


def check_quiet_gate(ready, enabled):
    # Older baseline binaries omit this field. A candidate must positively
    # confirm the experiment before any synthetic microphone input is sent.
    value = ready.get("voice_quiet_gate_ms", 0)
    require(type(value) is int and value == (100 if enabled else 0), "unexpected voice quiet gate")


async def run(binary, fixtures, show_answers=False, remote=False, *, voice_quiet_gate=False):
    with tempfile.TemporaryDirectory() as home:
        # The remote allowlist passes only the private route and fresh store.
        # Even an offline Piper fixture must not select on-client inference.
        env = cv.local_env(home, workers=False, remote=remote)
        require(remote or not voice_quiet_gate, "quiet comparison needs remote preview")
        flags = ["--voice-quiet-gate"] if voice_quiet_gate else []
        app = await asyncio.create_subprocess_exec(
            str(Path(binary).resolve()), "--launcher", *flags, env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            url = (await asyncio.wait_for(app.stdout.readline(), 20)).decode().strip()
            origin, _, token = url.partition("/#token=")
            require(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{2,5}", origin) and token, "invalid launcher")
            os.environ["no_proxy"] = os.environ["NO_PROXY"] = "*"
            async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                          open_timeout=5, close_timeout=2) as ws:
                probe = Harness(ws, app.pid, show_answers, remote=remote)
                await probe.send(type="auth", token=token)
                ready = json.loads(await asyncio.wait_for(ws.recv(), 5))
                require(ready.get("type") == "ready" and ready.get("live") is False
                        and ready.get("remote", False) is remote and ready.get("local_asr") is (not remote)
                        and all(ready.get(k) is True for k in ("voice", "agent", "tts"))
                        and (not remote or ready.get("model") == env["RT_REMOTE_MODEL"]),
                        "missing private gateway preview capabilities" if remote else "missing local preview capabilities")
                check_quiet_gate(ready, voice_quiet_gate)
                try:
                    await asyncio.wait_for(probe.run(fixtures, len(CASES)), 210)
                except Exception:
                    probe.failure()
                    raise
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 5)
            except asyncio.TimeoutError:
                app.kill()
                await app.wait()
                raise Check("launcher shutdown timeout") from None
        require(app.returncode == 0, "launcher exit error")
        summarize(probe.rows, probe.counts, remote=remote)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--check", action="store_true", help="validate prompts and synthesize only")
    parser.add_argument("--remote", action="store_true",
                        help="use RT_REMOTE_* for all inference through a private loopback gateway")
    parser.add_argument("--voice", choices=("espeak", "piper"), default="espeak",
                        help="input speech synthesizer for the same held-out prompts")
    parser.add_argument("--show-synthetic-answers", action="store_true",
                        help="include bounded synthetic question and follow-up answers in JSONL")
    args = parser.parse_args()
    route = {"remote": True} if args.remote else {}
    try:
        check_holdout()
        audio = piper_audio() if args.voice == "piper" else cv.audio
        fixtures = [synthesize(case, audio) for case in CASES]
        digest = sha256(b"".join(frame for frames, _ in fixtures for frame in frames)).hexdigest()
        report(fixtures=len(fixtures), voice=args.voice, pcm_sha256=digest, **route)
        if not args.check:
            asyncio.run(run(args.binary, fixtures, args.show_synthetic_answers, remote=args.remote))
    except Exception as exc:
        report(status="failed", voice=args.voice, **route,
               reason=str(exc) if isinstance(exc, Check) else type(exc).__name__)
        raise SystemExit(1) from None
    report(status="preflight" if args.check else "passed", voice=args.voice, **route)
