"""Linux-only synthetic Piper diagnostics. No release rebuild or model downloads.

Set RT_PIPER_PYTHON and RT_PIPER_MODEL as for piper_memory.py. Session mode
also uses continuous_voice.py's loopback-only environment, controls and gates.
Compare counts and deltas within the same worker. VmRSS, RssAnon and VmHWM
are Linux estimates. A trim delta measures only pages releasable by glibc.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
from time import monotonic_ns


# Inject only in the test interpreter. The binary still supplies the complete
# embedded worker and handles genuine interruptions, drain deadlines and reset.
PROLOGUE = r'''
from time import monotonic_ns
import os
_epoch = monotonic_ns()
_events = open(_trace_path, "a", buffering=1, encoding="ascii")
_number = 0
if _trim_ms:
    import ctypes
    _trim = ctypes.CDLL(None).malloc_trim
    _trim.argtypes = [ctypes.c_size_t]
    _trim.restype = ctypes.c_int

def _log(event, **fields):
    print(json.dumps(dict(event=event, epoch=_epoch, ns=monotonic_ns(),
                          seq=_number, **fields)), file=_events)

def _mem():
    with open("/proc/self/status") as f:
        values = {key: int(rest.split()[0]) for line in f
                  for key, _, rest in [line.partition(":")]
                  if key in ("VmRSS", "RssAnon", "VmHWM")}
    return {k + "_mib": round(v / 1024, 3) for k, v in values.items()}

_log("boot")
'''
BEGIN = r'''
_number += 1
_largest = _total = _frames = 0
_first = None
_log("start", input_bytes=size, **_mem())
_begin = monotonic_ns()
'''
FRAME = r'''
if _first is None:
    _first = round((monotonic_ns() - _begin) / 1e6, 2)
_largest = max(_largest, len(pcm))
_total += len(pcm)
_frames += 1
'''
END = r'''
_before = _mem()
_extra = {}
if _trim_ms and _largest >= _trim_ms * 48:
    _then = monotonic_ns()
    _rc = _trim(0)
    _cost = (monotonic_ns() - _then) / 1e6
    _after = _mem()
    _extra = dict(trim_ms=round(_cost, 3), trim_return=_rc,
                  after_trim_mib=_after["VmRSS_mib"],
                  released_mib=round(_before["VmRSS_mib"] - _after["VmRSS_mib"], 3))
_log("end", first_frame_ms=_first, frames=_frames,
     largest_ms=round(_largest / 48, 1), generated_ms=round(_total / 48, 1),
     **_before, **_extra)
'''


def instrument(code, path, trim_ms, no_arena):
    from textwrap import indent
    config = f"_trace_path = {str(path)!r}\n_trim_ms = {trim_ms}\n"
    for key, extra, spaces in (
        ("started = perf_counter()", config + PROLOGUE, 0),
        ('sink.write(b"RTPIPER1")', '_log("ready", **_mem())', 0),
        ('for audio in voice.synthesize(phrase.decode("utf8")):', BEGIN, 4),
        ('sink.write(struct.pack("<I", len(pcm)))', FRAME, 8),
        ("sink.write(bytes(4))", END, 4),
    ):
        anchor = " " * spaces + key + "\n"
        if code.count(anchor) != 1:
            raise RuntimeError("Embedded worker changed; check diagnostic anchors")
        code = code.replace(anchor, indent(extra, " " * spaces) + "\n" + anchor)
    if no_arena:
        key = "options = ort.SessionOptions()"
        if code.count(key) != 1:
            raise RuntimeError("Unexpected ONNX options")
        code = code.replace(key, key + "\noptions.enable_cpu_mem_arena = False")
    return code


def mark(path, **fields):
    with path.open("a", encoding="ascii") as sink:
        print(json.dumps(dict(ns=monotonic_ns(), event="turn", **fields)), file=sink)


def trace(path):
    rows = sorted((json.loads(line) for line in path.read_text().splitlines()),
                  key=lambda row: row["ns"])
    if not rows:
        raise RuntimeError("Empty Piper trace")
    zero = rows[0]["ns"]
    epochs, pending, turn = {}, {}, {}
    for row in rows:
        if row["event"] == "turn":
            turn = {k: v for k, v in row.items() if k not in ("event", "ns")}
            continue
        worker = epochs.setdefault(row.pop("epoch"), len(epochs) + 1)
        key = worker, row["seq"]
        if row["event"] == "start":
            pending[key] = turn
        origin = pending.pop(key, turn) if row["event"] == "end" else turn
        elapsed = (row.pop("ns") - zero) / 1e6
        print(json.dumps(dict(piper=True, worker=worker, ms=round(elapsed, 2), **origin, **row)))
    print(json.dumps(dict(piper_summary=True, workers=len(epochs),
                          replacements=max(0, len(epochs) - 1),
                          incomplete_phrases=sorted(pending))), flush=True)
    if not epochs:
        raise RuntimeError("No Piper trace. Check the executable, wrapper and /tmp permissions.")


def replay(args, path):
    import signal
    import subprocess
    from piper_latency import SCRIPT, measure, timed_out
    from piper_memory import stats

    base = "A dog named Sam carried a small parcel"
    endings = ("", " past the clock", " past the clock and over the bridge",
               " past the clock and over the bridge before the sun came up")
    order = {"flat": [2] * 8, "ramp": [0, 0, 1, 1, 2, 2, 3, 3],
             "long-first": [3, 3, 2, 2, 1, 1, 0, 0]}[args.order]
    code = instrument(SCRIPT, path, args.trim_ms, args.no_arena)
    signal.signal(signal.SIGALRM, timed_out)
    proc = subprocess.Popen([os.environ["RT_PIPER_PYTHON"], "-I", "-u", "-c", code,
                             os.environ["RT_PIPER_MODEL"], "4"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    first, total = {}, {}
    try:
        signal.alarm(20)
        if proc.stdout.read(8) != b"RTPIPER1":
            raise RuntimeError("Piper failed to start")
        for index, rank in enumerate(order * args.blocks, 1):
            story = base + endings[rank] + "."
            chunks = [story]
            if args.split and rank >= 2:
                # A controlled change in prosody, for the replay only.
                a, b = story.split(" and over ")
                chunks = [a + ".", "And over " + b]
            for name, phrases in (("story", chunks), ("short", ["Two plus two equals four."])):
                mark(path, turn=index, rank=rank, sample=name)
                result = [measure(proc, phrase) for phrase in phrases]
                first.setdefault(name, []).append(result[0][0])
                total.setdefault(name, []).append(sum(t[1] for t in result))
    finally:
        signal.alarm(0)
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError("Piper stopped unexpectedly")
    for name in first:
        print(json.dumps(dict(sample=name, n=len(first[name]), first_ms=stats(first[name]),
                              total_ms=stats(total[name]))))


def session(args, path):
    import asyncio
    import continuous_voice as voice

    class Traced(voice.Probe):
        def update(self, raw):
            before = self.active
            super().update(raw)
            if self.active and self.active is not before:
                mark(path, turn=self.active.number, sample=self.active.prompt)

    # Exec, never fork another worker. Rust clears the child's environment,
    # so a private, test-only wrapper passes paths instead of environment flags.
    wrapper = path.with_name("interpreter")
    words = [sys.executable, "-I", str(Path(__file__).resolve()), "_worker",
             os.environ["RT_PIPER_PYTHON"], str(path), str(args.trim_ms), str(int(args.no_arena))]
    wrapper.write_text("#!/bin/sh\nexec " + shlex.join(words) + ' "$@"\n')
    wrapper.chmod(0o700)
    os.environ["RT_PIPER_PYTHON"] = str(wrapper)
    voice.Probe = Traced
    try:
        asyncio.run(voice.session(args))
    except voice.Check as error:
        voice.report(status="failed", reason=str(error))
        return 1
    voice.report(status="passed")
    return 0


def main():
    if sys.argv[1:2] == ["_worker"]:
        python, path, trim, no_arena, *argv = sys.argv[2:]
        if len(argv) != 6 or argv[:3] != ["-I", "-u", "-c"]:
            raise RuntimeError("Unexpected worker arguments")
        argv[3] = instrument(argv[3], path, int(trim), bool(int(no_arena)))
        os.execv(python, [python, *argv])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["session", "replay"])
    parser.add_argument("--trim-ms", type=int, default=0,
                        help="glibc only, trim after a frame at least this long (0 disables)")
    parser.add_argument("--no-arena", action="store_true")
    parser.add_argument("--binary", default="target/release/realtime-desktop")
    parser.add_argument("--turns", type=int, choices=range(20, 61, 5), default=30)
    parser.add_argument("--no-workers", action="store_true")
    parser.add_argument("--managed", action="store_true", help="session only, start private local models")
    parser.add_argument("--blocks", type=int, choices=range(1, 9), default=3)
    parser.add_argument("--order", choices=["flat", "ramp", "long-first"], default="ramp")
    parser.add_argument("--split", action="store_true", help="replay only, split long stories")
    args = parser.parse_args()
    if args.managed and args.mode != "session":
        parser.error("Use --managed only with session")
    if not 0 <= args.trim_ms <= 60000 or (args.split and args.mode != "replay"):
        parser.error("Choose --trim-ms from 0 to 60000 and use --split only for replay")
    for key in ("RT_PIPER_PYTHON", "RT_PIPER_MODEL"):
        value = Path(os.getenv(key, ""))
        if not value.is_absolute() or not value.is_file():
            parser.error("Set an absolute file path for " + key)
    print(json.dumps(dict(experiment=args.mode, no_arena=args.no_arena, trim_ms=args.trim_ms,
                          order=args.order, blocks=args.blocks, split=args.split)), flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "metrics"
        path.touch(mode=0o600)
        try:
            if args.mode == "session":
                return session(args, path)
            replay(args, path)
        finally:
            if path.stat().st_size or sys.exc_info()[0] is None:
                trace(path)


if __name__ == "__main__":
    raise SystemExit(main())
