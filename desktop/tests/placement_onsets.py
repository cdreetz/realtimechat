"""Paced private GPU speech diagnostic, with no WebKit, devices or host actions.

In the gateway_vision.py Linux venv on the isolated private vision server:
    python -I -B tests/placement_onsets.py --clip /tmp/place.pcm --repeats 2 --trace

One JSON line per offset, then totals. Times start at the first frame including
any leading silence. Subtract silence_ms to compare with the original clip.
Trace entries are [arrival_ms, landmark, relay_class, changed, post_commit].
The aligned decoded_samples array counts cumulative 24 kHz samples at each
partial decode. A null entry means the server supplied no progress evidence.
Counts and first times cover pre-commit responses. Held and unsafe include
late responses too, since the relay sees them even if the app ignores them.
Stable means two successive changed literal hypotheses include the whole
left target. This is evidence only. No execution or planner is simulated.
"""
import argparse
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import signal
import stat
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway_vision as gw
import placement_relay as relay


# Same input as placement_voice.recording. Keep the isolated upload free of
# dependencies on the WebKit, helper and simulated desktop test runners.
CLIP = "22f30b8f87d52806564f32e750bd9666d0e2ce523322a2a34832cde7c61c6e12"
SIZE = 208022
OFFSETS = (0, 20, 40, 60, 80)
LEFT = relay.COMMAND.lower().rsplit(" and ", 1)[0]
AND = LEFT + " and"
COUNTED = ("left", "stable_left", "bare_and", "dangling", "nonliteral_tail",
           "bare_after_left", "held", "unsafe")


def recording(path):
    flags = os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW
    with os.fdopen(os.open(path, flags), "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != SIZE:
            raise ValueError
        pcm = stream.read(SIZE + 1)
    if len(pcm) != SIZE or sha256(pcm).hexdigest() != CLIP:
        raise ValueError
    # Match Build 34's usual 209280-byte segment rather than adding a
    # second VAD. This is the whole clip plus alignment and one quiet frame.
    return pcm + bytes(-SIZE % gw.FRAME + gw.FRAME)


def classify(text, held):
    literal = relay.allowed(text, False)
    if literal:
        disposition = "literal"
    elif held < 16 and relay.UNSTABLE.fullmatch(text):
        disposition = "held"
    else:
        disposition = "unsafe"
    clean = text.lower().rstrip(".,!?")
    left = clean == LEFT or clean.startswith(LEFT + " ")
    if left and not literal:
        mark = "nonliteral_tail"
    elif clean == AND:
        mark = "bare_and" if text.lower() == AND else "dangling"
    elif clean == LEFT:
        mark = "left"
    elif clean == AND + " explain" or clean.startswith(AND + " explain "):
        mark = "topic"
    elif left:
        mark = "suffix"
    else:
        mark = "other"
    return mark, disposition, left and literal


class Evidence:
    def __init__(self, trace):
        self.row = dict(partials=0, late=0, changed=0, first_partial_ms=None)
        if trace:
            self.row["trace"] = []
            self.row["decoded_samples"] = []
        for key in COUNTED:
            self.row[key] = 0
            self.row["first_" + key + "_ms"] = None
        self.previous = None
        self.previous_left = False
        self.visible = None
        self.visible_mark = None

    def count(self, key, at):
        if not self.row[key]:
            self.row["first_" + key + "_ms"] = at
        self.row[key] += 1

    def observe(self, raw, at, committed, *, sent_samples=0):
        if not isinstance(raw, str) or len(raw) > 32768:
            raise ValueError
        try:
            event = relay.message(raw.encode("utf-8"))
            relay.validate_transcript(event, sent_samples)
        except relay.Rejected:
            raise ValueError from None
        row, text = self.row, event["text"]
        if event["final"]:
            if not committed:
                raise ValueError
            row.update(final_ms=at, exact_final=relay.allowed(text, True),
                       verbatim_final=text == relay.COMMAND + ".",
                       normalized_exact=re.findall("[a-z]+", text.lower()) == relay.COMMAND.lower().split())
            return True
        if row["partials"] >= 64:
            raise ValueError
        if not row["partials"]:
            row["first_partial_ms"] = at
        row["partials"] += 1
        mark, disposition, left = classify(text, row["held"])
        changed = text != self.previous
        self.previous = text
        if "trace" in row:
            row["trace"].append([at, mark, disposition, changed, committed])
            row["decoded_samples"].append(event.get("decoded_samples"))
        if disposition != "literal":
            self.count(disposition, at)
        if committed:
            row["late"] += 1
            return False
        if mark in ("bare_and", "dangling", "nonliteral_tail"):
            self.count(mark, at)
        if changed:
            row["changed"] += 1
            if left:
                self.count("left", at)
                if self.previous_left:
                    self.count("stable_left", at)
            self.previous_left = left
        # A held guess never reaches the helper. Once an unsafe guess has
        # appeared the live relay would refuse the entire connection.
        if disposition == "literal" and not row["unsafe"] and text != self.visible:
            if mark == "bare_and" and self.visible_mark in ("left", "dangling", "bare_and"):
                self.count("bare_after_left", at)
            self.visible, self.visible_mark = text, mark
        return False


def phase(auth, clip, silence, trace):
    if silence not in OFFSETS:
        raise ValueError
    pcm = bytes(silence * 48) + clip
    evidence = Evidence(trace)
    row = evidence.row
    connect = monotonic()
    with gw.speech(auth, "intent=transcription") as ws:
        row.update(silence_ms=silence, pcm_bytes=len(pcm), connect_ms=gw.ms(connect))
        ws.send(json.dumps(relay.UPDATE))
        start = monotonic()
        lag = 0.0
        for offset in range(0, len(pcm), gw.FRAME):
            target = start + offset / 48000
            # Receive continuously between frames. Draining only after the
            # commit would incorrectly time every partial near the final.
            while (left := target - monotonic()) > 0:
                try:
                    raw = ws.recv(timeout=left)
                except TimeoutError:
                    break
                evidence.observe(raw, gw.ms(start), False, sent_samples=offset // 2)
            lag = max(lag, monotonic() - target)
            ws.send(pcm[offset:offset + gw.FRAME])
        commit = monotonic()
        ws.send(json.dumps(relay.COMMIT))
        row.update(commit_ms=round((commit - start) * 1000, 2), max_lag_ms=round(lag * 1000, 2))
        while True:
            raw = ws.recv(timeout=max(0, commit + 8 - monotonic()))
            at = gw.ms(start)
            if evidence.observe(raw, at, True, sent_samples=len(pcm) // 2):
                row["commit_to_final_ms"] = round(at - row["commit_ms"], 2)
                return row


def totals(rows):
    scores = ("exact_final", "normalized_exact", "verbatim_final")
    return dict(type="summary", trials=len(rows),
                **{key: sum(row[key] for row in rows) for key in scores + COUNTED},
                **{key + "_trials": sum(bool(row[key]) for row in rows) for key in COUNTED})


def expired(*_):
    # A timeout during a paced recv must not be mistaken for a frame tick.
    raise RuntimeError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clip", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 11))
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    rows = []
    stage = "fixture"
    try:
        if not __debug__ or sys.platform != "linux":
            raise RuntimeError
        signal.signal(signal.SIGALRM, expired)
        signal.alarm(5)
        pcm = recording(args.clip)
        stage = "health"
        signal.alarm(435)
        auth = gw.ready(private=True)
        stage = "stream"
        for index in range(args.repeats):
            for silence in (OFFSETS if index % 2 == 0 else reversed(OFFSETS)):
                signal.alarm(25)
                row = phase(auth, pcm, silence, args.trace)
                row.update(type="trial", repeat=index + 1)
                print(json.dumps(row, separators=(",", ":")), flush=True)
                rows.append(row)
        passed = all(row["exact_final"] and not row["unsafe"] for row in rows)
        print(json.dumps(dict(totals(rows), passed=passed), separators=(",", ":")))
        return int(not passed)
    except (Exception, KeyboardInterrupt):
        print(json.dumps(dict(type="failure", stage=stage, completed=len(rows))))
        return 1
    finally:
        signal.alarm(0)


if __name__ == "__main__":
    sys.exit(main())
