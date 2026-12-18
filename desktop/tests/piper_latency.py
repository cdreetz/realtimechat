"""Measure the actual Piper process with constant synthetic inputs only."""
import argparse
import json
import os
from pathlib import Path
import signal
from statistics import median
import struct
import subprocess
from time import perf_counter

SCRIPT = (Path(__file__).resolve().parents[1] / "crates/speech/src/piper.py").read_text()
SAMPLES = {
    "short": "Four.",
    "answer": "Two plus two equals four.",
    "sentence": "I opened the calculator and moved the editor to the left.",
}


def timed_out(_signal, _frame):
    raise TimeoutError("Piper worker did not complete a frame within 20 seconds")


def measure(process, text):
    signal.alarm(20)
    payload = text.encode()
    start = perf_counter()
    process.stdin.write(struct.pack("<I", len(payload)) + payload)
    process.stdin.flush()
    first = None
    total = 0
    while True:
        header = process.stdout.read(4)
        if len(header) != 4:
            raise RuntimeError("Piper exited before completing the phrase")
        size, = struct.unpack("<I", header)
        if not size:
            break
        assert not size % 2 and size + total <= 60 * 48000
        piece = process.stdout.read(min(size, 960))
        assert len(piece) == min(size, 960)
        if first is None:
            first = perf_counter()
        tail = size - len(piece)
        assert len(process.stdout.read(tail)) == tail
        total += size
    end = perf_counter()
    assert first and total > 0
    return [(first - start) * 1000, (end - start) * 1000, total / 48]


def compare(args, cuda):
    """Same phrases, CPU budget and interpreter. Exclude startup and the warm-up."""
    phrases = (
        "Four.", "Done.", "Opening Notes.", "I found two windows.",
        "The editor is ready.", "Two plus two equals four.",
        "I moved it to the left.", "Which file should I open?",
        "The calculation is complete.", "I can put them side by side.",
    )
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    command = [args.python, "-I", "-u", "-c", SCRIPT, args.model, "4", "--warm"]
    marker = b"RTPIPER1"
    if cuda:
        command.append("--cuda")
        marker += b"RTCUDAV1"
        for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
            if key in os.environ:
                env[key] = os.environ[key]
    start = perf_counter()
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)
    try:
        signal.alarm(20)
        if proc.stdout.read(len(marker)) != marker:
            raise RuntimeError("Voice worker failed its startup check")
        ready = round((perf_counter() - start) * 1000, 1)
        for phase in ("first", "repeat"):
            first, total, audio = zip(*(measure(proc, phrase) for phrase in phrases))
            print(json.dumps(dict(device="cuda" if cuda else "cpu", phase=phase,
                                  count=len(phrases), ready_ms=ready,
                                  first_ms=[round(t, 2) for t in first],
                                  median_first_ms=round(median(first), 2),
                                  median_total_ms=round(median(total), 2),
                                  median_audio_ms=round(median(audio), 2))), flush=True)
    finally:
        signal.alarm(0)
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run(args, threads, warm):
    command = [args.python, "-I", "-u", "-c", SCRIPT, args.model, str(threads), "--profile"]
    if warm:
        command.append("--warm")
    start = perf_counter()
    proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    try:
        signal.alarm(20)
        for line in proc.stderr:
            if line.startswith(b"PIPER "):
                stats = json.loads(line[6:])
                break
        else:
            raise RuntimeError("Worker did not initialize. Check the Piper installation and model.")
        if proc.stdout.read(8) != b"RTPIPER1":
            raise RuntimeError("Piper did not send its readiness marker")
        stats.update(threads=threads, warm=warm, ready_ms=round((perf_counter() - start) * 1000, 1))
        stats["first_short_ms"] = round(measure(proc, SAMPLES["short"])[0], 1)
        hot = {name: [] for name in SAMPLES}
        for _ in range(args.rounds):
            for name, sample in SAMPLES.items():
                hot[name].append(measure(proc, sample))
        stats["hot"] = {}
        for name, values in hot.items():
            first, total, audio = zip(*values)
            stats["hot"][name] = {
                "first_ms": round(median(first), 1), "worst_ms": round(max(first), 1),
                "total_ms": round(median(total), 1), "audio_ms": round(median(audio), 1),
            }
        print(json.dumps(stats), flush=True)
    finally:
        signal.alarm(0)
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=os.getenv("RT_PIPER_PYTHON"))
    parser.add_argument("--model", default=os.getenv("RT_PIPER_MODEL"))
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--rounds", type=int, choices=range(1, 51), default=4)
    parser.add_argument("--compare-cuda", action="store_true",
                        help="Compare ten short phrases twice per device using four CPU threads")
    args = parser.parse_args()
    if not args.python or not args.model:
        parser.error("Specify --python and --model or set RT_PIPER_PYTHON and RT_PIPER_MODEL")
    signal.signal(signal.SIGALRM, timed_out)
    if args.compare_cuda:
        for cuda in (True, False):
            compare(args, cuda)
    else:
        for n in args.threads:
            for warm in [False, True]:
                run(args, n, warm)
