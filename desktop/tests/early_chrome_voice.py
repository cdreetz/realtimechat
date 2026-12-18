"""Paced, unfiltered Chrome placement and question on a private gateway. Preview only.

Linux generation uses the same RT_PIPER_PYTHON and RT_PIPER_MODEL as chrome_layout_voice.
    python3 -IB tests/early_chrome_voice.py --write-clip /tmp/early.pcm
Linux replay uses RT_GATEWAY_TOKEN_FILE and the managed private loopback endpoint.
    python3 -IB tests/early_chrome_voice.py --clip /tmp/early.pcm --sha256 DIGEST --tts
For Mac replay add --sandbox ID --binary /path/to/verified/realtime-desktop.
For two new windows side by side, add --pair to both generation and replay.
Add --clause-pause to --pair --write-clip to generate the guarded Mac fixture.
This renders two clauses separately and inserts 100 ms of silence between them.
To vary speech onset in preview add --lead-in-ms 40 or 80 during export.
The live relay only accepts the unshifted two-clause recording.
Pair stops after the independent answer and never sends a movement follow-up.
Use --baseline for final-only Build 39 (single) or Build 49 (pair). Use only this synthetic
recording and its generated digest. No microphone, playback or live desktop.

All times in ms from the first scheduled frame except followup times (from
typed submission). Audio-end leads compare with the completed WebSocket send
of the last frame above the fixture's amplitude threshold. Also report the
sample timestamp and last unpadded clip frame. Positive leads mean earlier.
Panel partials measure literal growth, not private decoder progress counters.
opening_trace contains up to 64 ordered panel observations. prefix is the
count of matching initial fixture words. shape describes alignment against
the fixture, relation compares adjacent hypotheses. Neither is authority.
Use partials_at_dispatch as a one-based index into this trace.
"""
import argparse
import asyncio
import json
import logging
from pathlib import Path
import re
import sys
from time import monotonic
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import chrome_layout_voice as layout
from continuous_voice import Check, SILENCE, require
from forecast_voice import ms
from remote_action import PREVIEW, feed


PROMPT = "Open a new Chrome window on the left and explain how gravity works on planet Earth."
WORDS = PROMPT[:-1].lower().split()
PAIR_PROMPT = "Open two new Chrome windows side by side and explain how gravity works on planet Earth."
PAIR = {"kind": "chrome", "mode": "pair"}
PAIR_WORDS = PAIR_PROMPT[:-1].lower().split()
PAIR_DIGITS = ["open", "2", *PAIR_WORDS[2:]]


def pair_with_pause():
    held = layout.voice.held
    first, second = PAIR_PROMPT.split(" and ")
    first += "."
    second = "And " + second
    with patch.object(held, "CASES", [held.Case("question", first + "|" + second)]):
        audio = held.piper_audio()
    return b"".join(held.trimmed(first, audio) + [SILENCE] * 5 + held.trimmed(second, audio))


def masked(text, expected=WORDS):
    return re.sub(r"[^ ,.!?]+", lambda m: m[0] if m[0].isascii() and m[0].lower() in expected
                  else "[?]", text[:256])


def words(text):
    return re.split(r"[ ,.!?]+", text.lower().strip(" ,.!?")) if text.isascii() else []


def growing(previous, current, expected=WORDS):
    # Two consecutive partials must both contain the complete command and
    # the question introduction, with a real topic by the second one.
    return (10 <= len(previous) < len(current) <= len(expected) and len(current) >= 12
            and previous == current[:len(previous)] and current == expected[:len(current)])


def shape(text, current, expected=WORDS):
    """Describe simple differences from a prefix without serializing any tokens."""
    if not text.isascii():
        return 0, "non_ascii"
    if not current or current == [""]:
        return 0, "empty"
    n = len(current)
    k = next((i for i, (a, b) in enumerate(zip(current, expected)) if a != b),
             min(n, len(expected)))
    if k == n:
        return k, "full" if k == len(expected) else "prefix"
    if k == len(expected):
        return k, "extra_tail"
    if k == n - 1 and expected[k].startswith(current[k]):
        return k, "truncated_word"
    if n > 2 * len(expected):
        return k, "long"
    if (k + 1 < n <= len(expected) and current[k:k+2] == expected[k:k+2][::-1]
            and current[k+2:] == expected[k+2:n]):
        return k, "swapped"
    # Require an aligned suffix to distinguish an insertion or omission.
    # A single unrecognized last token alone can't settle what happened.
    if any(current[j:] == expected[k:k+n-j] for j in range(k+1, n)):
        return k, "extra"
    if any(current[k:] == expected[j:j+n-k] for j in range(k+1, len(expected))):
        return k, "missing"
    if k == n - 1:
        return k, "different_tail"
    if current[k+1:] == expected[k+1:n]:
        return k, "substitution"
    return k, "mixed"


def opening_observation(previous, current, text, at, last_at, growth, expected=WORDS):
    prefix, alignment = shape(text, current, expected)
    if last_at is None:
        relation = "first"
    elif current == previous:
        relation = "same"
    elif current[:len(previous)] == previous:
        relation = "extends"
    elif previous[:len(current)] == current:
        relation = "shorter"
    else:
        relation = "revision"
    # This describes only the spelling accepted by the live fixture. It
    # doesn't check its sequence, audio progress, or observer requirements.
    literal = (10 <= prefix == len(current)
               and text.removesuffix(".").lower() == " ".join(expected[:prefix]))
    return dict(elapsed_ms=at, gap_ms=None if last_at is None else round(at - last_at, 2),
                tokens=0 if current == [""] else min(len(current), 33), prefix=prefix,
                shape=alignment, relation=relation, literal=literal, growth=growth)


class Input:
    def __init__(self, ws, pcm, row):
        samples = memoryview(pcm).cast("h")
        end = next((i for i in range(len(samples), 0, -1) if abs(samples[i - 1]) > 120), 0)
        require(end and len(pcm) % 960 == 0, "Expected a framed synthetic speech clip.")
        self.ws, self.row = ws, row
        self.frames = len(pcm) // 960
        self.audible = (end + 479) // 480
        self.sent = 0
        row.update(input_ms=self.frames * 20, last_audible_sample_ms=round(end / 24, 2),
                   max_send_lag_ms=0)
        self.start = monotonic()

    async def send(self, frame):
        await self.ws.send(frame)
        at = ms(self.start)
        self.row["max_send_lag_ms"] = max(self.row["max_send_lag_ms"], round(at - self.sent * 20, 2))
        self.sent += 1
        if self.sent == self.audible:
            self.row["last_audible_sent_ms"] = at
        if self.sent == self.frames:
            self.row["last_input_sent_ms"] = at


def timings(row):
    for key in ("dispatch", "done", "model", "answer", "reply_done", "first_pcm", "audible_pcm"):
        stamp = row.get(key + "_ms")
        if stamp is None:
            continue
        if "final_ms" in row:
            row["final_to_" + key + "_ms"] = round(stamp - row["final_ms"], 2)
        if key in ("dispatch", "done"):
            for name, end in (("final", "final_ms"), ("audio_end", "last_audible_sent_ms"),
                              ("input_end", "last_input_sent_ms")):
                if end in row:
                    row[key + "_before_" + name + "_ms"] = round(row[end] - stamp, 2)


def check_timing(row, baseline=False, *, require_early_receipt=True):
    # Check only after measuring the whole route, including the follow-up.
    if baseline:
        build = 49 if row.get("pair") is True else 39
        require(not row["early"] and row["dispatch_ms"] >= row["final_ms"],
                f"Build {build} baseline must dispatch only after final.")
        return
    require(row["early"] and row["dispatch_before_final_ms"] > 0,
            "No Chrome dispatch before final.")
    require(row["growth_before_dispatch"], "Missing two growing question partials.")
    require(row["dispatch_before_audio_end_ms"] > 0, "Dispatch missed the last audible input frame.")
    require(not require_early_receipt or row["done_before_final_ms"] > 0,
            "Chrome receipt arrived after final.")


async def measure(ws, pcm, row, tts, *, receipt=PREVIEW):
    """Return the action ID. Only single windows support a placement follow-up."""
    pair = row.get("pair") is True
    target = PAIR if pair else layout.NEW
    partials = row.setdefault("partials", [])
    trace = row["opening_trace"] = []
    previous, growth = [], False
    ident, reply = None, ""
    listening = thinking = False
    source = Input(ws, pcm, row)
    start = source.start
    sender = asyncio.create_task(feed(source, pcm + SILENCE * 60, start))
    try:
        await layout.expect(ws, "clear_audio")
        await layout.expect(ws, "state", state="hearing")
        row["hearing_ms"] = ms(start)
        while not (listening and "done_ms" in row and (not tts or "audible_pcm_ms" in row)):
            item = await layout.packet(ws)
            at = ms(start)
            if isinstance(item, bytes):
                require(tts and "answer_ms" in row, "Unexpected reply audio.")
                row.setdefault("first_pcm_ms", at)
                if any(abs(x) > 120 for x in memoryview(item).cast("h")):
                    row.setdefault("audible_pcm_ms", at)
            elif item["type"] == "transcript":
                require("final_ms" not in row, "Duplicate utterance.")
                text = item["text"]
                current = words(text)
                # Both spellings can identify the exact pair. Keep the raw
                # tokens for adjacency so a revised count isn't growth.
                expected = WORDS
                if pair:
                    expected = PAIR_DIGITS if current[:2] == ["open", "2"] else PAIR_WORDS
                if item["final"]:
                    row.update(final_ms=at, transcript=masked(text, expected), recognized=current == expected)
                    sender.cancel()
                    require(source.sent >= source.frames, "Premature speech boundary.")
                    require(row["recognized"], "ASR missed the exact command or question.")
                else:
                    partials.append([at, masked(text, expected)])
                    if text.strip():
                        row.setdefault("first_partial_ms", at)
                    growth = growing(previous, current, expected)
                    if len(trace) < 64:
                        last_at = trace[-1]["elapsed_ms"] if trace else None
                        trace.append(opening_observation(previous, current, text, at, last_at, growth, expected))
                    else:
                        row["opening_trace_truncated"] = True
                    if growth:
                        row.setdefault("first_growth_ms", at)
                    previous = current
            elif item["type"] == "action":
                require(item["action"] == target and type(item["id"]) is int
                        and 0 < item["id"] < 2**53, "Unexpected Chrome action.")
                if item["status"] == "running":
                    require(ident is None and item["early"] is ("final_ms" not in row)
                            and item["detail"] == "", "Duplicate dispatch or bad early flag.")
                    ident = item["id"]
                    row.update(dispatch_ms=at, early=item["early"], partials_at_dispatch=len(partials),
                               growth_before_dispatch=item["early"] and growth)
                else:
                    require(ident == item["id"] and item["status"] == "done" and "done_ms" not in row
                            and item["early"] is row["early"] and item["detail"] == receipt,
                            "Unexpected, failed or duplicate Chrome receipt.")
                    row["done_ms"] = at
                    if pair:
                        row["pair_operations"] = 1
                    if row.get("stop_after_action"):
                        require(receipt == PREVIEW and row["early"] and row["growth_before_dispatch"]
                                and "final_ms" not in row and source.sent < source.audible,
                                "No verified action while still speaking.")
                        stop = monotonic()
                        await ws.send('{"type":"stop"}')
                        await layout.expect(ws, "mic", enabled=False)
                        await layout.expect(ws, "clear_audio")
                        row["stop_clear_ms"] = ms(stop)
                        await layout.expect(ws, "state", state="idle")
                        # Deliver the rest of the input, including the normal
                        # endpoint silence. No final, model, audio or new
                        # action should arrive after the Stop barrier.
                        await sender
                        await layout.send(ws, type="heartbeat", id=1)
                        await layout.expect(ws, "heartbeat", id=1)
                        row["quiet_after_stop_ms"] = ms(stop)
                        return ident
            elif item["type"] == "metric":
                # packet() exposes only Model start. No provider speculation
                # or second call is permitted on this mixed local request.
                require(thinking and "model_ms" not in row, "Unexpected planner request.")
                row["model_ms"] = at
            elif item["type"] == "reply":
                text = item["text"]
                require("model_ms" in row and "reply_done_ms" not in row
                        and not item.get("interrupted") and text.startswith(reply), "Unexpected reply.")
                reply = text
                if item["final"]:
                    row.update(reply_done_ms=at, on_topic=layout.on_topic(text), answer_chars=len(text))
                    require("answer_ms" in row and row["on_topic"], "Missing streamed gravity explanation.")
                elif text.strip():
                    row.setdefault("answer_ms", at)
            elif item["type"] == "state" and item["state"] == "thinking":
                require("final_ms" in row and not thinking, "Unexpected command boundary.")
                thinking = True
            else:
                require(item["type"] == "state" and item["state"] == "listening" and not listening
                        and "reply_done_ms" in row, "Unexpected work during speech.")
                listening = True
        require("first_partial_ms" in row, "Missing partial recognition.")
        return ident
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        timings(row)
        require(not isinstance(result, Exception), "Paced PCM feed failed.")


async def trial(ws, pcm, row, tts, live):
    require(not live, "Preview required.")
    ident = await measure(ws, pcm, row, tts)
    if row.get("stop_after_action"):
        require("final_ms" not in row and row["done_before_audio_end_ms"] > 0,
                "The voice turn ended before Stop.")
        return
    if row.get("pair") is True:
        # A pair has no single target. Drain queued PCM up to the Stop
        # receipt and reject extra actions, approvals, replies or requests.
        await ws.send('{"type":"stop"}')
        item = await layout.packet(ws)
        while tts and isinstance(item, bytes):
            item = await layout.packet(ws)
        require(isinstance(item, dict) and item["type"] == "mic" and item["enabled"] is False,
                "Expected Stop after exactly one pair.")
        await layout.expect(ws, "clear_audio")
        await layout.expect(ws, "state", state="idle")
        await layout.send(ws, type="heartbeat", id=1)
        await layout.expect(ws, "heartbeat", id=1)
    else:
        await layout.follow(ws, row, tts, ident)
    check_timing(row, baseline=row["baseline"])


def main():
    logging.disable(logging.CRITICAL)
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    parser.add_argument("--tts", action="store_true")
    parser.add_argument("--port", type=int, default=9041)
    parser.add_argument("--sandbox")
    parser.add_argument("--write-clip", type=Path)
    parser.add_argument("--clip", type=Path)
    parser.add_argument("--sha256")
    parser.add_argument("--pair", action="store_true", help="Preview a side-by-side pair, no follow-up.")
    parser.add_argument("--clause-pause", action="store_true",
                        help="Export the two-clause pair recording for the guarded Mac test.")
    parser.add_argument("--lead-in-ms", type=int, choices=(0, 40, 80), default=0,
                        help="Prepend silence during pair export for onset sensitivity tests.")
    parser.add_argument("--baseline", action="store_true", help="Require a final-only result (39 single, 49 pair).")
    parser.add_argument("--stop-after-action", action="store_true",
                        help="Stop during speech, then keep sending the fixed audio to check for late work.")
    args = parser.parse_args()
    if not __debug__ or not 1 <= args.port <= 65535 or sys.platform not in ("linux", "darwin"):
        parser.error("Use Linux or macOS with assertions and a loopback port.")
    if (bool(args.clip) != (args.sha256 is not None)
            or (args.clause_pause or args.lead_in_ms) and not (args.pair and args.write_clip)
            or args.clip and not re.fullmatch("[a-f0-9]{64}", args.sha256)
            or args.write_clip and (args.clip or args.tts or args.baseline or args.stop_after_action)
            or args.stop_after_action and args.baseline):
        parser.error("Export offline or replay with --clip and --sha256.")
    if sys.platform == "darwin":
        if not args.clip or not re.fullmatch("[a-z0-9]{16,48}", args.sandbox or "") or args.port != 9041:
            parser.error("Mac preview requires --sandbox ID --clip PATH --sha256 DIGEST.")
    elif args.sandbox is not None:
        parser.error("Use Linux on the gateway itself.")
    row = dict(reference=PAIR_PROMPT if args.pair else PROMPT, partials=[], tts=args.tts, baseline=args.baseline,
               stop_after_action=args.stop_after_action)
    if args.pair:
        row["pair"] = True
    try:
        # Reuse the original seeded renderer, strict clip checks, SSH owner
        # checks, managed-profile preflight and preview-only launcher.
        with patch.object(layout, "trial", trial):
            if args.clip:
                layout.run(args, row)
            else:
                # Keep the layout module's original command and action intact.
                with patch.object(layout.voice, "PROMPT", row["reference"]):
                    pcm = pair_with_pause() if args.clause_pause else layout.voice.fixture()
                if args.lead_in_ms:
                    row["lead_in_ms"] = args.lead_in_ms
                    pcm = bytes(48 * args.lead_in_ms) + pcm
                    require(len(pcm) <= 6 * 48000, "Shifted clip exceeds replay limit.")
                with patch.object(layout, "recording", return_value=pcm):
                    layout.run(args, row)
    except (Exception, KeyboardInterrupt) as exc:
        row["reason"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
        frame = exc.__traceback__
        while frame:
            if frame.tb_frame.f_code.co_filename == __file__:
                row["failed_line"] = frame.tb_lineno
            frame = frame.tb_next
    print(json.dumps(dict(row, passed="reason" not in row), separators=(",", ":")), flush=True)
    return int("reason" in row)


if __name__ == "__main__":
    sys.exit(main())
