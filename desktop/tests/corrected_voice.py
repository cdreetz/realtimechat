"""Twelve new spoken turns in a single disposable preview session.

Use --remote with RT_REMOTE_BASE_URL, RT_REMOTE_MODEL and RT_REMOTE_API_KEY
pointing to a loopback private gateway or tunnel. The gateway can use either
a hosted or a private planner. Without --remote use the heldout_voice.py
local environment. --voice piper changes only the synthetic input voice.

The original harness reports its usual hit and latency fields. strict_hit
also requires the ordered acoustic cues below and a strict preceding hit for
each follow-up. Every strict hit is required. Only PCM reaches the helper.
Explicit Stop interrupts two unfinished inputs, not an already speaking reply.
"""
import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from unittest.mock import patch

import continuous_voice as cv
import heldout_voice as held
from score_voice import subsequence, words


@dataclass(frozen=True)
class Prompt(held.Case):
    cues: str = ""


CASES = (
    Prompt("question", "The lease ends in March|sorry, I meant June, so what month does it end?",
           "june", gap=6, cues="march june"),
    Prompt("follow", "Which calendar month comes just after that one?", "july", cues="month after"),
    Prompt("restart", "Can you explain how a camera turns light into a picture?"),
    Prompt("question", "My interview is in Vienna|actually it's in Madrid, so where is my interview?",
           "madrid", gap=9, cues="vienna madrid"),
    Prompt("follow", "Which country am I going to for the interview?", "spain", cues="country interview"),
    Prompt("negative", "Please do not launch Calculator since I have the answer.", cues="not launch calculator"),
    Prompt("revision", "Put the browser on the left side|actually maximize that window instead.",
           actions=("snap_window.browser.maximize",), gap=5, cues="browser left maximize"),
    Prompt("restart", "I'd like to hear the story of the first ocean voyage."),
    Prompt("question", "Our picnic is on Monday|wait, it's on Thursday, so when is our picnic?",
           "thursday", gap=8, cues="monday thursday"),
    Prompt("follow", "What day of the week is two days later?", "saturday", cues="day two days later"),
    Prompt("negative", "Never move the editor window without asking me.", cues="never move editor"),
    Prompt("revision", "Open Notes on the right|actually put Notes on the left instead.",
           actions=("open_app.notes", "snap_window.notes.left"), gap=7, cues="notes right left"),
)


class Results:
    """Add acoustic evidence to held-out scores without changing their grading."""

    def __init__(self):
        self.rows = []

    def __call__(self, **row):
        if "turn" in row:
            case = CASES[row["turn"] - 1]
            heard = ["two" if w == "2" else w for text in row["heard"] for w in words(text)]
            cues = case.cues.split()
            # Restarts have no final transcript. The harness instead requires
            # a nonempty partial, no final, tool, token or PCM, and Stop ack.
            cue_hit = subsequence(cues, heard) if cues else None
            linked = case.kind != "follow" or self.rows[-1]["strict_hit"]
            first = next((t for t, text in row["partials"] if text.strip()), row["final_ms"])
            row.update(cues=cues, cue_hit=cue_hit, strict_hit=row["hit"] and cue_hit is not False and linked,
                       first_transcript_ms=first)
            self.rows.append(row)
        elif row.get("summary"):
            totals = Counter(r["kind"] for r in self.rows)
            hits = Counter(r["kind"] for r in self.rows if r["strict_hit"])
            stops = [r for r in self.rows if r["kind"] == "restart"]
            row.update(strict_scores={k: [hits[k], n] for k, n in totals.items()},
                       strict_failed_turns=[r["turn"] for r in self.rows if not r["strict_hit"]],
                       missing_cues=[r["turn"] for r in self.rows if r["cue_hit"] is False],
                       first_transcript_ms=cv.distribution(self.rows, "first_transcript_ms"),
                       stop_to_clear_ms=cv.distribution(stops, "stop_to_clear_ms"))
        cv.report(**row)


def run(args):
    # The harness binds its profile and JSONL writer at module scope. Replace
    # only these two names for this single run, including offline synthesis.
    prior = {held.normalized(case.text) for case in held.CASES}
    cv.require(all(held.normalized(case.text) not in prior for case in CASES),
               "overlap with original held-out prompts")
    results = Results()
    with patch.object(held, "CASES", CASES), patch.object(held, "report", results):
        held.check_holdout()
        for i, case in enumerate(CASES, 1):
            if case.kind != "restart":
                cv.require(case.cues and subsequence(case.cues.split(), words(case.text)),
                           f"invalid ordered cues at turn {i}")
            if case.kind in ("question", "follow"):
                target = case.target
                domain = next((group for group in held.LABELS if target in group), None)
                cv.require(domain and len(domain) > 1, f"missing answer domain at turn {i}")
                other = min(domain - {target})
                cv.require(held.answer_ok(target, target) and not held.answer_ok("not " + target, target)
                           and not held.answer_ok(target + " or " + other, target),
                           f"invalid answer grading at turn {i}")
        audio = held.piper_audio() if args.voice == "piper" else cv.audio
        fixtures = [held.synthesize(case, audio) for case in CASES]
        digest = sha256(b"".join(frame for frames, _ in fixtures for frame in frames)).hexdigest()
        cv.report(profile="corrected", fixtures=len(CASES), voice=args.voice,
                  pcm_sha256=digest, remote=args.remote)
        if not args.check:
            asyncio.run(held.run(args.binary, fixtures, args.show_answers, remote=args.remote,
                                  voice_quiet_gate=getattr(args, "voice_quiet_gate", False)))
            cv.require(len(results.rows) == len(CASES) and all(r["strict_hit"] for r in results.rows),
                       "corrected conversation quality miss")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--remote", action="store_true", help="use only the RT_REMOTE_* loopback gateway")
    parser.add_argument("--voice", choices=("espeak", "piper"), default="espeak")
    parser.add_argument("--check", action="store_true", help="check prompt separation and synthesize only")
    parser.add_argument("--show-answers", action="store_true", help="include filtered synthetic answers")
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        cv.report(status="failed", voice=args.voice, remote=args.remote,
                  reason=str(exc) if isinstance(exc, cv.Check) else type(exc).__name__)
        raise SystemExit(1) from None
    cv.report(status="preflight" if args.check else "passed", voice=args.voice, remote=args.remote)
