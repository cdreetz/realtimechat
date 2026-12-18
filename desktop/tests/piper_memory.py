"""Long Linux Piper allocation probe. The default is the actual embedded worker."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
from statistics import median
import subprocess

from piper_latency import SCRIPT, measure, timed_out

PHRASES = (
    "Four.", "One plus four equals five.",
    "What a beautiful sunny day! The dog was excited to go outside.",
    "The answer to two plus two is four.", "Seven.", "One more than six is seven.", "Six.",
    "All around the town, an old dog named Sam would carry little parcels home to his friends.",
)


def rss(pid):
    pages = int((Path("/proc") / str(pid) / "statm").read_text().split()[1])
    return round(pages * os.sysconf("SC_PAGE_SIZE") / 1048576, 2)


def stats(values):
    return {"median": round(median(values), 2),
            "p95": round(sorted(values)[math.ceil(0.95 * len(values)) - 1], 2)}


def run(args):
    code = SCRIPT
    if args.no_arena:
        # Change only the allocation strategy, in a temporary interpreter.
        key = "options = ort.SessionOptions()"
        if code.count(key) != 1:
            raise RuntimeError("Failed to identify the worker's ONNX options")
        code = code.replace(key, key + "\noptions.enable_cpu_mem_arena = False")
    proc = subprocess.Popen([args.python, "-I", "-u", "-c", code, args.model, "4"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            env={"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    try:
        signal.alarm(20)
        if proc.stdout.read(8) != b"RTPIPER1":
            raise RuntimeError("Worker failed to start")
        first, total, resident = [], [], []
        initial = rss(proc.pid)
        for i in range(args.phrases):
            start, end, _ = measure(proc, PHRASES[i % len(PHRASES)])
            first.append(start)
            total.append(end)
            resident.append(rss(proc.pid))
            n = i + 1
            if n in (8, 32, 64) or n % 128 == 0 or n == args.phrases:
                print(json.dumps(dict(arena=not args.no_arena, phrases=n, initial_mib=initial,
                                      rss_mib=resident[-1], peak_sampled_mib=max(resident),
                                      first_ms=stats(first), total_ms=stats(total))), flush=True)
    finally:
        signal.alarm(0)
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    if proc.returncode:
        raise RuntimeError("Worker did not exit cleanly")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", default=os.getenv("RT_PIPER_PYTHON"))
    parser.add_argument("--model", default=os.getenv("RT_PIPER_MODEL"))
    parser.add_argument("--phrases", type=int, default=1024)
    parser.add_argument("--no-arena", action="store_true")
    args = parser.parse_args()
    if not args.python or not args.model or not 8 <= args.phrases <= 8192:
        parser.error("Set the Piper paths and select between 8 and 8192 phrases")
    signal.signal(signal.SIGALRM, timed_out)
    run(args)
