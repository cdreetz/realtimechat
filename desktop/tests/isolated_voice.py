"""Supplemental synthetic negatives, corrections and spoken Stop on a private gateway.

Use the corrected_voice.py --remote environment, then run from desktop/
    python3 tests/isolated_voice.py --voice piper --binary target/release/realtime-desktop

Each case gets a fresh preview helper, one synthetic input grant and no
playback. A spoken Stop ends that process. No case retries or re-arms it.
These observations never replace a missing turn in a continuous run.
"""
import argparse
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import tempfile
from time import monotonic
from unittest.mock import patch

import websockets

import continuous_voice as cv
import heldout_voice as held
from corrected_voice import CASES, Prompt
from remote_action import enable_mic
from score_voice import stop, subsequence, words


PROFILE = CASES + (Prompt("stop", "Never mind."), Prompt("stop", "Stop."))
SELECTED = (6, 7, 11, 12, 13, 14)
# Same corpus as docs/correction-h200-{espeak,piper}.jsonl, including t12
# even when a false Stop at t11 prevented that turn from reaching the app.
DIGEST = {
    "espeak": "fc691c62d21d42be44d2aa2d787461d8ff51d20d99f800123dd7979e058b63bf",
    "piper": "0cf8498267a1f496dac710f9777373fde3759f7128e40ed46dfe210fc6470bf5",
}


def fixtures(voice):
    # Preserve the original seeded ONNX request sequence before rendering
    # additional phrases. Synthesizing just the selected clips changes PCM.
    audio = held.piper_audio() if voice == "piper" else cv.audio
    clips = [held.synthesize(case, audio) for case in PROFILE]
    digest = sha256(b"".join(frame for frames, _ in clips[:len(CASES)] for frame in frames)).hexdigest()
    cv.require(digest == DIGEST[voice], "original profile PCM mismatch")
    return clips


class Observation(held.Harness):
    """Use the same action lifecycle checks while observing a spontaneous Stop."""

    def __init__(self, number, frames):
        super().__init__(None, None, remote=True)
        self.case = PROFILE[number - 1]
        self.trial = self.pending = held.Trial(number, self.case.kind, 0,
                                              audio_hash=sha256(b"".join(frames)).hexdigest(),
                                              fixture_frames=len(frames))
        self.off = self.cleared = 0
        self.spoken = self.tagged = self.done = False
        self.events = 0

    def update(self, raw):
        cv.require(isinstance(raw, str), "unexpected playback")
        event = json.loads(raw)
        kind = event["type"]
        t = self.trial
        if kind == "action":
            self.events += 1
        if kind == "mic":
            cv.require(event["enabled"] is False and not self.off, "unexpected mic restart")
            self.off = monotonic()
            self.spoken = stop(t.latest)
            cv.require(self.spoken, "unexpected mic loss")
            if "reason" in event or "phrase" in event:
                cv.require(event.get("reason") == "spoken_stop" and
                           event.get("phrase") == t.latest.strip().lower().rstrip(".!?,").strip(),
                           "wrong spoken Stop reason")
                self.tagged = True
            return
        if self.off:
            if kind == "clear_audio" and not self.cleared:
                self.cleared = monotonic()
                return
            if kind == "state" and event["state"] == "idle" and self.cleared:
                self.done = True
                return
            # A revoked early action can complete its cancellation before clear.
            cv.require(kind == "action" and event["status"] == "cancelled" and not self.cleared,
                       "stale event after Stop")
        cv.require(kind != "speech_link" and (kind != "clear_audio" or self.pending is t),
                   "unexpected input boundary")
        super().update(raw)
        if kind == "state" and event["state"] == "listening" and t.finished:
            cv.require(t.final and t.sent >= t.fixture_frames and not t.pending, "premature reply")
            self.done = True

    def result(self, error=None):
        t, case = self.trial, self.case
        expected = list(case.actions)
        actions = [r["label"] for r in t.requests]
        unexpected = (self.events != 2 * len(actions) or actions != expected[:len(actions)]
                      or any(r["before_revision"] and r["label"].startswith("snap_window.")
                             for r in t.requests))
        cue = held.correction_evidence(case, t.latest)
        if case.kind == "stop":
            recognized = self.spoken and words(t.latest.lower().replace("nevermind", "never mind")) == words(case.text)
            hit = recognized and bool(self.cleared) and not (t.token or t.finished)
        else:
            recognized = subsequence(case.cues.split(), words(t.latest))
            hit = recognized and bool(t.final and t.finished) and not self.off
        hit = bool(hit and self.done and not error and not unexpected
                   and actions == expected == t.completed and not t.cancelled and not t.pending)
        return dict(case=t.number, profile_turn=t.number if t.number <= len(CASES) else None,
                    kind=case.kind, pcm_sha256=t.audio_hash, fixture_frames=t.fixture_frames,
                    frames_sent=t.sent, recognized=recognized, correction_cue=cue,
                    final=bool(t.final), spoken_stop=self.spoken, reason_confirmed=self.tagged,
                    expected_stop=case.text if case.kind == "stop" else None,
                    matched_stop=" ".join(words(t.latest)) if self.spoken else None,
                    false_stop=self.spoken and case.kind != "stop", mic_off_ms=cv.ms(t.started, self.off),
                    clear_ms=cv.ms(t.started, self.cleared), expected=expected, actions=actions,
                    completed=t.completed, cancelled=t.cancelled, unexpected_action=unexpected,
                    action_events=self.events, error=error, hit=hit)


async def play(ws, probe, frames, split):
    t = probe.trial
    for i, frame in enumerate(frames + [cv.SILENCE] * 60):
        target = t.started + .02 * i
        await asyncio.sleep(max(0, target - monotonic()))
        if probe.off:
            return
        cv.require(monotonic() - target < .25, "fixture scheduling overrun")
        if i == split:
            t.correction = monotonic()
        await ws.send(frame)
        t.sent = i + 1


async def exercise(app, model, probe, clip):
    line = await asyncio.wait_for(app.stdout.readline(), 5)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
    cv.require(link, "unexpected launcher")
    origin, token = (s.decode() for s in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await ws.send(json.dumps(dict(type="auth", token=token)))
        ready = json.loads(await asyncio.wait_for(ws.recv(), 3))
        cv.require(ready["type"] == "ready" and ready["model"] == model
                   and all(ready[k] is False for k in ("live", "local_asr", "server_tasks"))
                   and all(ready[k] is True for k in ("remote", "voice", "agent")),
                   "not a private preview")
        await enable_mic(ws)  # Exactly one synthetic grant. TTS disabled.
        probe.trial.started = monotonic()
        sender = asyncio.create_task(play(ws, probe, *clip))
        try:
            while not probe.done:
                probe.update(await ws.recv())
        finally:
            sender.cancel()
            result, = await asyncio.gather(sender, return_exceptions=True)
            if isinstance(result, Exception):
                raise result


async def trial(binary, probe, clip):
    with tempfile.TemporaryDirectory() as home:
        env = cv.local_env(home, workers=False, remote=True)
        app = await asyncio.create_subprocess_exec(
            str(binary), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            await asyncio.wait_for(exercise(app, env["RT_REMOTE_MODEL"], probe, clip), 15)
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 4)
            except asyncio.TimeoutError:
                app.kill()
                await app.wait()
                raise cv.Check("shutdown timeout") from None
        cv.require(app.returncode == 0, "abnormal helper shutdown")


async def run(args):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    binary = args.binary.resolve(strict=True)
    rows = []
    with patch.object(held, "CASES", PROFILE):
        clips = fixtures(args.voice)
        cv.report(profile="supplemental", original_sha256=DIGEST[args.voice], voice=args.voice,
                  cases=SELECTED, remote=True)
        for number in SELECTED:
            clip = clips[number - 1]
            probe = Observation(number, clip[0])
            try:
                await trial(binary, probe, clip)
                row = probe.result()
            except Exception as exc:
                row = probe.result(str(exc) if isinstance(exc, cv.Check) else type(exc).__name__)
            cv.report(**row)
            rows.append(row)
            if row["error"] and not probe.trial.started:
                break  # A launch/configuration failure prevents any audio.
    passed = sum(r["hit"] for r in rows)
    cv.report(summary=True, status="passed" if passed == len(SELECTED) else "failed",
              passed=passed, required=len(SELECTED),
              failed=[r["case"] for r in rows if not r["hit"]], unrun=SELECTED[len(rows):],
              false_stops=[r["case"] for r in rows if r["false_stop"]],
              unexpected_actions=[r["case"] for r in rows if r["unexpected_action"]],
              cancellations=sum(len(r["cancelled"]) for r in rows))
    return int(passed != len(SELECTED))


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice", choices=DIGEST, default="piper")
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    try:
        raise SystemExit(asyncio.run(run(parser.parse_args())))
    except Exception as exc:
        cv.report(status="failed", reason=str(exc) if isinstance(exc, cv.Check) else type(exc).__name__)
        raise SystemExit(2) from None
