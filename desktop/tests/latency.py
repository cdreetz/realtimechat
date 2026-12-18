"""Repeat the full audio → real X11 window probe. Run on the test host only."""
import math
import os
import re
import statistics
import subprocess
import sys

samples = []
trials = int(sys.argv[1]) if len(sys.argv) > 1 else 10
if not os.getenv("RT_WHISPER_MODEL") or not 1 <= trials <= 100:
    sys.exit("Set RT_WHISPER_MODEL to ggml-tiny.en.bin and choose 1–100 trials.")
for trial in range(trials):
    run = subprocess.run(
        ["sh", "tests/desktop.sh", *sys.argv[2:3]], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, timeout=40
    )
    match = re.search(
        r"First confirmed window ([\d.]+) ms, ([-\d.]+) ms after boundary transcript, "
        r"([\d.]+) ms before final transcript", run.stdout
    )
    if run.returncode or not match:
        print(run.stdout)
        sys.exit(f"Trial {trial + 1} failed. Refusing to pool incomplete results.")
    print(trial + 1, match[0], flush=True)
    samples.append(tuple(map(float, match.groups())))
for label, values in zip(("From start", "From boundary", "Lead over final"), zip(*samples)):
    p95 = sorted(values)[math.ceil(.95 * trials) - 1]
    print(f"{label} n={trials} median={statistics.median(values):.1f} ms p95={p95:.1f} ms")
