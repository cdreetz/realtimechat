"""Paced ASR only, on one private H200 with two CUDA + asr-timing builds.

python -IB tests/asr_onset_compare.py --baseline OLD --candidate NEW \
  --pair PAUSED.pcm --single UNBROKEN.pcm --calculator CALC.pcm --stop STOP.pcm [--noise]

Use Python 3.10+, websockets 15, /root/rt and private raw 24 kHz s16le
fixtures. --noise adds a second sweep with the same deterministic room
noise on both arms. The clock starts before preroll. Growth is evidence
at the ASR socket, not a prediction of a controller action. Missing growth
is diagnostic; a non-exact lexical final fails after all arms have run.
"""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import random
import re
import signal
import socket
import stat
from statistics import median
import sys
import tempfile
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_cancel_compare import ARMS, FRAME, connect, gate, launch, pg, report, trace, wire


# The actual ASR commits in build50-mac.json, after the helper's VAD:
# 301 frames for the pair, 218 for Calculator. Keep the two original
# 5800 ms recordings separate, even though the expected words agree.
FIXTURES = {
    "pair": (278400, 301, "41c6897d1fdc3e0def2891ba8f8e03a18fc608a1ee37663d522052e0273f94cb"),
    "single": (278400, 301, "1b2c7124994a82bf636aaf8a1460548f512e9e5db89c087c1abbe4d9cc7ab2a0"),
    "calculator": (208022, 218, "22f30b8f87d52806564f32e750bd9666d0e2ce523322a2a34832cde7c61c6e12"),
    # Synthetic Piper "Stop now." plus 16 frames of trailing silence.
    "stop": (45120, 63, "9a6387ea2ce843cca1149ecbfee8c39d3a21689a58e0f4a456c26b1f8c5a1668"),
}
PAIR = "open two new chrome windows side by side and explain how gravity works on planet earth"
TARGETS = (PAIR, PAIR.replace("two", "2", 1))
OFFSETS = (0, 40, 80)
SEED = 5043


def fixture(name, path):
    size, frames, digest = FIXTURES[name]
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        st = os.fstat(fd)
        wire.require(stat.S_ISREG(st.st_mode) and stat.S_IMODE(st.st_mode) in (0o400, 0o600)
                     and st.st_uid == os.geteuid() and st.st_size == size)
        raw = stream.read(size + 1)
    wire.require(sha256(raw).hexdigest() == digest)
    # Same clean-fixture cutoff as early_chrome_voice.Input. Do not
    # reclassify the artificial noise as the end of the spoken phrase.
    samples = memoryview(raw).cast("h")
    last = next(i for i in reversed(range(len(samples))) if abs(samples[i]) > 120)
    return raw.ljust(frames * FRAME, b"\0"), last // 480


def room_noise(pcm):
    # Correlated room floor plus a little broadband hiss, about -56 dBFS.
    # Mix once at maximum lead-in and slice so the noise on the utterance
    # stays identical even as its alignment with the decoder changes.
    rng = random.Random(SEED)
    samples = array("h", pcm)
    low = 0
    for i, x in enumerate(samples):
        low = int(.875 * low) + rng.randint(-45, 45)
        samples[i] = min(32767, max(-32768, x + low + rng.randint(-18, 18)))
    return samples.tobytes()


def words(text):
    return tuple(re.split(r"[ ,.!?]+", text.lower().strip(" ,.!?"))) if text.isascii() else ()


def growth(previous, current, targets):
    # Same lexical cut as early_chrome_voice.growing. Never normalize a
    # correction from "2" to "two" into agreement across adjacent updates.
    return (10 <= len(previous) < len(current) <= 16 and len(current) >= 12
            and previous == current[:len(previous)]
            and any(current == target[:len(current)] for target in targets))


def assess(name, events, cutoff, commit):
    targets = {"calculator": (gate.COMMAND.lower(),), "stop": ("stop now",)}.get(name, TARGETS)
    expected = tuple(map(words, targets))
    end, _, final = events[-1]
    wire.require(end >= commit)
    updates = events[:-1]
    nonempty = [at for at, _, text in updates if text.strip()]
    # Preserve both lexical and strict literal results. The latter matches
    # the single trailing period and exact spaces of the Mac relay.
    result = dict(exact=words(final) in expected,
                  literal_final=final.isascii() and any(
                      re.fullmatch(re.escape(t) + r"[.!?]?", final.lower()) for t in targets),
                  commit_ms=round(commit, 2), commit_to_final_ms=round(end - commit, 2),
                  last_spoken_frame_ms=round(cutoff, 2), partials=len(updates),
                  nonempty=len(nonempty), first_partial_ms=round(nonempty[0], 2) if nonempty else None,
                  partials_before_end=sum(at < cutoff for at, _, _ in updates))
    if name == "stop":
        result["first_stop_partial_ms"] = next(
            (round(at, 2) for at, _, text in updates if words(text) in expected), None)
    if name in ("calculator", "stop"):
        return result
    previous = ()
    prior_literal = False
    prefixes = []
    literal_at = lexical_at = None
    for at, samples, text in updates:
        if at >= cutoff:
            break
        current = words(text)
        literal = (10 <= len(current) <= 16 and text.isascii()
                   and text.removesuffix(".").lower() == " ".join(current)
                   and any(current == target[:len(current)] for target in expected))
        if literal:
            prefixes.append([round(at, 2), samples, len(current)])
        if growth(previous, current, expected):
            if lexical_at is None:
                lexical_at = at
            if prior_literal and literal and literal_at is None:
                literal_at = at
        # Empty, malformed or revised guesses break adjacency.
        previous, prior_literal = current, literal
    result.update(literal_prefixes=prefixes, lexical_growth=lexical_at is not None,
                  literal_growth=literal_at is not None,
                  growth_lead_ms=None if literal_at is None else round(cutoff - literal_at, 2))
    return result


def receive(ws, start, size):
    events = []
    deadline = start + size / 48000 + 8
    for _ in range(64):
        raw = ws.recv(timeout=max(0, deadline - monotonic()))
        at = (monotonic() - start) * 1000
        wire.require(type(raw) is str)
        event = gate.message(raw.encode())
        gate.validate_transcript(event, size // 2)
        cut = event.get("decoded_samples")
        if not event["final"]:
            wire.require(type(cut) is int and (not events or cut > events[-1][1]))
        events.append((at, cut, event["text"]))
        if event["final"]:
            return events
    raise ValueError


def transmit(ws, pcm, last):
    ws.send(json.dumps(wire.UPDATE))
    with ThreadPoolExecutor(max_workers=1) as pool:
        start = monotonic()
        reader = pool.submit(receive, ws, start, len(pcm))
        lag = 0
        for i in range(len(pcm) // FRAME):
            due = start + max(10, i) * .020
            if (delay := due - monotonic()) > 0:
                sleep(delay)
            if reader.done():
                reader.result()
                raise ValueError
            if i == last:
                cutoff = (monotonic() - start) * 1000
            ws.send(pcm[i * FRAME:(i + 1) * FRAME])
            lag = max(lag, monotonic() - due)
        commit = (monotonic() - start) * 1000
        ws.send(json.dumps(wire.COMMIT))
        return reader.result(timeout=9), cutoff, commit, round(lag * 1000, 2)


def trial(server, name, pcm, last, sequence):
    proc, port, inode, token, path = server
    with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
        wire.require(proc.poll() is None and wire.listener(proc.pid, port) == inode)
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with connect(f"ws://127.0.0.1:{port}{wire.ASR}", sock=sock, proxy=None,
                     additional_headers={"Authorization": "Bearer " + token}, compression=None,
                     open_timeout=4, close_timeout=1, max_size=32768, max_queue=64) as ws:
            events, cutoff, commit, lag = transmit(ws, pcm, last)
    delivered = [(cut, bool(text.strip())) for _, cut, text in events[:-1]]
    rows = trace(path, sequence, len(pcm) // 2, delivered)
    return dict(**assess(name, events, cutoff, commit), send_lag_ms=lag,
                partial_cuts=[r["samples"] for r in rows if not r["done"]][:8],
                passes=len(rows), timed_outputs=sum(r["sent"] for r in rows),
                stale=sum(r["stale"] for r in rows), superseded=sum(r["superseded"] for r in rows),
                decode_ms=round(sum(r["decode_ms"] for r in rows), 2),
                final_decode_ms=rows[-1]["decode_ms"], final_samples=rows[-1]["samples"])


def summary(rows):
    for arm in ARMS:
        for name in FIXTURES:
            runs = [r for r in rows if r["arm"] == arm and r["clip"] == name]
            fields = {k: sum(r[k] for r in runs) for k in ("exact", "literal_final", "timed_outputs")}
            if name == "stop":
                stops = [r["first_stop_partial_ms"] for r in runs if r["first_stop_partial_ms"] is not None]
                fields.update(stop_partials=len(stops), median_stop_ms=median(stops) if stops else None)
            if name in ("pair", "single"):
                leads = [r["growth_lead_ms"] for r in runs if r["literal_growth"]]
                fields.update(literal_growth=len(leads), lexical_growth=sum(r["lexical_growth"] for r in runs),
                              median_lead_ms=median(leads) if leads else None)
            report(status="summary", arm=arm, clip=name, noisy=runs[0]["noisy"], trials=len(runs),
                   median_commit_to_final_ms=median(r["commit_to_final_ms"] for r in runs), **fields)


class Arguments(argparse.ArgumentParser):
    def error(self, _message):
        self.exit(2, "Invalid diagnostic arguments. Use --help.\n")


def main():
    parser = Arguments(description=__doc__)
    for key in (*ARMS, *FIXTURES):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--repeats", type=int, choices=range(1, 5), default=1)
    noise = parser.add_mutually_exclusive_group()
    noise.add_argument("--noise", action="store_true")
    noise.add_argument("--noise-only", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    os.umask(0o077)
    wire.require(sys.platform == "linux" and sys.byteorder == "little")
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, pg.interrupted)
    modes = (False, True) if args.noise else (args.noise_only,)
    signal.alarm(120 + len(modes) * args.repeats * 160)
    clips = {name: fixture(name, getattr(args, name)) for name in FIXTURES}
    with tempfile.TemporaryDirectory(dir="/root") as temp, ExitStack() as stack:
        servers, hashes = {}, {}
        for arm, slot in zip(ARMS, ("base", "wide")):
            servers[arm], hashes[arm] = launch(stack, getattr(args, arm), slot, Path(temp))
        wire.require(hashes["baseline"] != hashes["candidate"])
        report(status="ready", gateway_sha256=hashes, repeats=args.repeats, seed=SEED)
        sequence = failures = 0
        for noisy in modes:
            rows = []
            audio = {}
            for name, (pcm, _) in clips.items():
                padded = bytes(max(OFFSETS) * 48) + pcm
                audio[name] = room_noise(padded) if noisy else padded
            for r in range(args.repeats):
                for i, offset in enumerate(OFFSETS if r % 2 == 0 else OFFSETS[::-1]):
                    for name, (_, last) in clips.items():
                        sequence += 1
                        pcm = audio[name][(max(OFFSETS) - offset) * 48:]
                        # Reverse order on each repeat of the same clip and offset.
                        for arm in (ARMS if (sequence + i + r) % 2 else ARMS[::-1]):
                            result = trial(servers[arm], name, pcm, last + offset // 20, sequence)
                            row = dict(arm=arm, clip=name, noisy=noisy, offset_ms=offset,
                                       repeat=r + 1, sequence=sequence, **result)
                            rows.append(row)
                            report(status="trial", **row)
                            failures += int(not result["exact"])
            summary(rows)
        report(status="complete", trials_per_arm=sequence, incorrect_finals=failures)
    return int(failures != 0)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        line, frame = 0, exc.__traceback__
        while frame:
            if frame.tb_frame.f_code.co_filename == __file__:
                line = frame.tb_lineno
            frame = frame.tb_next
        report(status="failed", error=type(exc).__name__, line=line)
        sys.exit(1)
