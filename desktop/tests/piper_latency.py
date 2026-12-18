"""Measure the actual Piper process with constant synthetic inputs only."""
import argparse
from array import array
import io
import json
import os
from pathlib import Path
import signal
from statistics import median
import struct
import subprocess
import sys
from time import perf_counter

SCRIPT = (Path(__file__).resolve().parents[1] / "crates/speech/src/piper.py").read_text()
SAMPLES = {
    "short": "Four.",
    "answer": "Two plus two equals four.",
    "sentence": "I opened the calculator and moved the editor to the left.",
}


def timed_out(_signal, _frame):
    raise TimeoutError("Piper worker did not complete a frame within 20 seconds")


def measure(process, text, *, acknowledged_pcm=None):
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
        rest = process.stdout.read(size - len(piece))
        assert len(rest) == size - len(piece)
        if acknowledged_pcm is not None:
            # Production GPU workers wait for the supervisor after every sentence.
            process.stdin.write(b"\x01")
            process.stdin.flush()
            acknowledged_pcm.extend(piece)
            acknowledged_pcm.extend(rest)
        total += size
    end = perf_counter()
    signal.alarm(0)
    assert first and total > 0
    return [(first - start) * 1000, (end - start) * 1000, total / 48]


SWEEP = {
    "weekend": "Dallas, Austin and Houston weekend highs in Fahrenheit.",
    "short": SAMPLES["short"],
    "answer": SAMPLES["answer"],
    "clause": "Gravity pulls objects together,",
    "receipt": SAMPLES["sentence"],
    "follow_up": "Which window should I move?",
    "forecast": "Forecasts for three Texas cities this weekend, in Fahrenheit.",
    "explanation": "Earth's gravity keeps the moon in orbit as it travels around us.",
}


def variant(algorithm, nc1d):
    """Vary only cuDNN selection and how 1D convolutions are padded to 2D.

    Do not modify the installed worker or skip its startup CUDA trace. Fail
    closed if its baseline changes or ORT silently ignores an option.
    """
    original = '{"cudnn_conv_algo_search": "HEURISTIC"}'
    hook = "session.disable_fallback()"
    if SCRIPT.count(original) != 1 or SCRIPT.count(hook) != 1:
        raise RuntimeError("Check the current CUDA baseline before comparing")
    options = {"cudnn_conv_algo_search": algorithm}
    if nc1d:
        options["cudnn_conv1d_pad_to_nc1d"] = "1"
    check = f'''
        actual = session.get_provider_options()["CUDAExecutionProvider"]
        if (actual.get("cudnn_conv_algo_search") != {algorithm!r}
                or actual.get("cudnn_conv1d_pad_to_nc1d") != {str(int(nc1d))!r}):
            sys.stdout.buffer.write(b"BADOPTIONS")
            sys.stdout.buffer.flush()
            raise RuntimeError("Unexpected CUDA configuration")
'''
    return SCRIPT.replace(original, repr(options)).replace(hook, hook + check)


def quality(pcm):
    if len(pcm) < 960 or len(pcm) % 2:
        raise ValueError("Incomplete PCM")
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    rms = (sum(n * n for n in samples) / len(samples)) ** 0.5
    return round(rms, 1), samples.count(-32768) + samples.count(32767)


def sweep_worker(args, algorithm, nc1d):
    env = {"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    for key in ("CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH"):
        if key in os.environ:
            env[key] = os.environ[key]
    command = [args.python, "-I", "-u", "-c", variant(algorithm, nc1d),
               args.model, "4", "--cuda", "--frame-ack"]
    start = perf_counter()
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, env=env) as proc:
        try:
            signal.alarm(20)
            marker = proc.stdout.read(16)
            if marker.startswith(b"BADOPTIONS"):
                raise ValueError("options")
            if marker != b"RTPIPER1RTCUDAV1":
                raise RuntimeError("CUDA verification failed")
            ready = round((perf_counter() - start) * 1000, 2)
            rows = []
            for r in range(args.rounds):
                for name, text in SWEEP.items():
                    pcm = bytearray()
                    first, total, audio = measure(proc, text, acknowledged_pcm=pcm)
                    rms, clipped = quality(pcm)
                    rows.append(dict(phrase=name, iteration=r + 1, first_ms=round(first, 2),
                                     total_ms=round(total, 2), audio_ms=round(audio, 2),
                                     rms=rms, clipped=clipped))
            return ready, rows
        finally:
            signal.alarm(0)
            proc.stdin.close()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


def cuda_sweep(args):
    failed = False
    for algorithm, nc1d in (("HEURISTIC", False), ("DEFAULT", False),
                             ("HEURISTIC", True), ("DEFAULT", True)):
        config = dict(algorithm=algorithm, nc1d=nc1d)
        try:
            ready, rows = sweep_worker(args, algorithm, nc1d)
        except (AssertionError, OSError, RuntimeError, ValueError) as error:
            print(json.dumps(dict(config, failed="options" if str(error) == "options"
                                  else type(error).__name__)), flush=True)
            failed = True
            continue
        first = [row["first_ms"] for row in rows]
        weekend = [row["first_ms"] for row in rows if row["phrase"] == "weekend"]
        healthy = all(row["rms"] > 100 and not row["clipped"] for row in rows)
        failed |= not healthy
        print(json.dumps(dict(config, ready_ms=ready, pcm_ok=healthy, rows=rows,
                              median_first_ms=round(median(first), 2),
                              max_first_ms=max(first),
                              median_weekend_ms=round(median(weekend), 2))), flush=True)
    if failed:
        raise SystemExit(1)


def self_test():
    for algorithm in ("DEFAULT", "HEURISTIC"):
        for nc1d in (False, True):
            script = variant(algorithm, nc1d)
            compile(script, "<piper>", "exec")
            assert "any(map(ran_on_cuda" in script
            assert f"'cudnn_conv_algo_search': '{algorithm}'" in script
            assert ("'cudnn_conv1d_pad_to_nc1d': '1'" in script) == nc1d
    first = struct.pack("<h", 1000) * 480
    second = first * 2
    wire = b"".join(struct.pack("<I", len(b)) + b for b in (first, second, b""))
    for ack in (False, True):
        child = argparse.Namespace(stdin=io.BytesIO(), stdout=io.BytesIO(wire))
        pcm = bytearray() if ack else None
        onset, total, audio = measure(child, "test", acknowledged_pcm=pcm)
        assert 0 <= onset <= total and audio == 60
        assert child.stdin.getvalue() == b"\x04\0\0\0test" + b"\1" * (2 if ack else 0)
        if ack:
            assert pcm == first + second and quality(pcm) == (1000, 0)
    assert quality(bytes(960)) == (0, 0)
    assert quality(struct.pack("<hh", -32768, 32767) * 240)[1] == 480
    print("Piper sweep self-test passed")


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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-cuda", action="store_true",
                      help="Compare ten short phrases twice per device using four CPU threads")
    mode.add_argument("--cuda-sweep", action="store_true",
                      help="Compare four verified cuDNN settings on eight fixed phrases")
    mode.add_argument("--self-test", action="store_true",
                      help="Check probe framing and variants offline without launching Piper")
    args = parser.parse_args()
    signal.signal(signal.SIGALRM, timed_out)
    if args.self_test:
        self_test()
        raise SystemExit(0)
    if not args.python or not args.model:
        parser.error("Specify --python and --model or set RT_PIPER_PYTHON and RT_PIPER_MODEL")
    if args.cuda_sweep:
        cuda_sweep(args)
    elif args.compare_cuda:
        for cuda in (True, False):
            compare(args, cuda)
    else:
        for n in args.threads:
            for warm in [False, True]:
                run(args, n, warm)
