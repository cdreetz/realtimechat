"""Compare two CUDA + asr-timing gateways on a disposable provisioned H200.

python -IB tests/asr_cancel_compare.py --baseline OLD --candidate NEW --clip MAIL.pcm

Uses Python 3.10+, websockets 15 and /root/rt's pinned small.en and Piper.
Both test listeners are independent of the installed gateway. No helper,
microphone, forecast service, planner or desktop is involved. Each pair
replays the same 24 kHz Build 49 input, including endpoint silence.

Only compare time on the same stale, uncommitted decode cut. A trace shows
discard and wall time, not a native abort callback or GPU kernel duration.
Jitter is a positive control, never evidence of a paced latency improvement.
"""
import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import secrets
import signal
import socket
import stat
from statistics import median
import subprocess
import sys
import tempfile
from time import monotonic, sleep

from websockets.sync.client import connect

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "crates/gateway/tests")]
import asr_timing
import pace_context_relay as wire
import paired_gateways as pg
import placement_relay as gate


DIGEST = "9ddb6ff8967ef8bc13343f2e7a02b1477dfb0b7df97507fb82cd18e1b6aa4bff"
WORDS = ("hey can you open chrome and go to my email and find the last email from jeff "
         "so i can write a response also can you check on the weather in texas this weekend").split()
FRAME = 960
ARMS = ("baseline", "candidate")
MODES = ("paced", "jitter")


def report(**fields):
    print(json.dumps(fields, separators=(",", ":"), allow_nan=False), flush=True)


def recording(path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        wire.require(stat.S_ISREG(info.st_mode) and info.st_uid == os.geteuid()
                     and stat.S_IMODE(info.st_mode) in (0o400, 0o600) and info.st_size == 447360)
        pcm = stream.read(447361)
    wire.require(sha256(pcm).hexdigest() == DIGEST)
    return pcm + bytes(16 * FRAME)


def launch(stack, binary, port_slot, out):
    # Reuse only paired_gateways' port allocation. Both arms must use the
    # normal margins, including the listener normally used for wide context.
    token = secrets.token_hex(32)
    env = pg.environment(Path("/root/rt"), token, port_slot, out)
    env.pop("RT_ASR_PARTIAL_CONTEXT", None)
    path = Path(env["RT_ASR_TIMING_FILE"])
    proc = stack.enter_context(pg.child([binary.resolve(strict=True)], env, subprocess.DEVNULL))
    pg.wait_for_port(proc, port_slot)
    port = pg.PORTS[port_slot]
    inode, digest = wire.identity(proc.pid, port, False)
    wire.require(proc.poll() is None and path.is_file() and not path.is_symlink()
                 and path.stat().st_mode & 0o077 == 0)
    return (proc, port, inode, token, path), digest


def transmit(ws, audio, mode):
    ws.send(json.dumps(wire.UPDATE))
    start = monotonic()
    worst = 0
    for i in range(len(audio) // FRAME):
        # The helper releases preroll at about 200 ms. In the jitter control
        # delay the first eligible (600 ms) cut until 1060 ms. The following
        # 26 frames catch up 40 ms later, crossing the strict >500 ms gate.
        due = max(10, i) * .020
        if mode == "jitter" and 29 <= i <= 55:
            due = 1.060 if i == 29 else 1.100
        wait = start + due - monotonic()
        if wait > 0:
            sleep(wait)
        ws.send(audio[i * FRAME:(i + 1) * FRAME])
        worst = max(worst, monotonic() - start - due)
    commit = monotonic()
    ws.send(json.dumps(wire.COMMIT))
    # At most 47 partials at the minimum 200 ms stride. The sync client's
    # receive thread drains them during playback with a 64-frame queue.
    delivered = []
    for _ in range(64):
        raw = ws.recv(timeout=max(0, commit + 8 - monotonic()))
        arrived = monotonic()
        wire.require(type(raw) is str)
        event = gate.message(raw.encode())
        gate.validate_transcript(event, len(audio) // 2)
        text = event["text"]
        if event["final"]:
            exact = bool(re.fullmatch(r"[A-Za-z.,!? ]{1,512}", text)
                         and re.findall("[a-z]+", text.lower()) == WORDS)
            return delivered, dict(exact=exact, send_lag_ms=round(worst * 1000, 3),
                                   commit_to_final_ms=round((arrived - commit) * 1000, 3))
        delivered.append((event["decoded_samples"], bool(text.strip())))
    raise ValueError


def trace(path, trial, total, delivered):
    # The private writer is asynchronous. Wait for the newline of this
    # socket's final row and reject missing passes or unrelated traffic.
    deadline = monotonic() + 2
    while True:
        wire.require(path.stat().st_size < 2_000_000)
        raw = path.read_bytes()
        if raw.endswith(b"\n"):
            rows = [json.loads(line) for line in raw.splitlines()]
            wire.require(all(1 <= row["socket"] <= trial for row in rows))
            rows = [row for row in rows if row["socket"] == trial]
            if rows and rows[-1]["done"]:
                break
        wire.require(monotonic() < deadline)
        sleep(.01)
    previous = visible = pending = 0
    sent = []
    for index, row in enumerate(rows, 1):
        asr_timing.validate(row, trial, index, previous, visible)
        wire.require(row["new_samples"] >= pending and row["done"] == (index == len(rows)))
        previous, pending = row["samples"], row["pending_samples"]
        wire.require(previous + pending <= total and row["stale"] == (pending > 12000))
        if not row["done"] and row["sent"]:
            sent.append((previous, not row["blank"]))
            visible += int(not row["blank"])
    wire.require(sent == delivered and previous == total and rows[-1]["sent"] == 1)
    return rows


def trial(server, audio, mode, sequence):
    proc, port, inode, token, path = server
    with socket.create_connection(("127.0.0.1", port), timeout=3) as sock:
        wire.require(proc.poll() is None and wire.listener(proc.pid, port) == inode)
        # websockets leaves a supplied plain TCP socket's timeout alone.
        # The connect deadline must not terminate a quiet receive thread
        # when the gateway is discarding stale partials. recv has its own
        # absolute deadline and the parent also has a bounded alarm.
        sock.settimeout(None)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with connect(f"ws://127.0.0.1:{port}{wire.ASR}", sock=sock, proxy=None,
                     additional_headers={"Authorization": "Bearer " + token}, compression=None,
                     open_timeout=4, close_timeout=1, max_size=32768, max_queue=64) as ws:
            delivered, metrics = transmit(ws, audio, mode)
    rows = trace(path, sequence, len(audio) // 2, delivered)
    stale = [r for r in rows if r["stale"] and not r["superseded"]]
    metrics.update(passes=len(rows), partials=len(delivered), nonempty=sum(v for _, v in delivered),
                   stale=len(stale), superseded=sum(r["superseded"] for r in rows),
                   decode_ms=round(sum(r["decode_ms"] for r in rows), 3),
                   stale_decode_ms=round(sum(r["decode_ms"] for r in stale), 3),
                   queue_ms=round(sum(r["queue_ms"] for r in rows), 3),
                   first_decode_ms=rows[0]["decode_ms"], first_pending=rows[0]["pending_samples"],
                   final_decode_ms=rows[-1]["decode_ms"], final_samples=rows[-1]["samples"])
    cuts = {r["samples"]: r["decode_ms"] for r in stale
            if mode == "paced" or (r["pass"] == 1 and r["samples"] == 14400
                                   and r["pending_samples"] >= 12480)}
    return metrics, cuts


def summarize(mode, pairs):
    exact = all(a["exact"] and b["exact"] for a, b, _ in pairs)
    comparable = [cuts for _, _, cuts in pairs if cuts]
    status = "no_matched_stale_cut"
    if not exact:
        status = "recognition_failed"
    elif comparable:
        status = "inconclusive"
        # Report only a repeatable observation, with both run orders.
        if len(comparable) == len(pairs) >= 2 and all(
                cut["baseline_ms"] - cut["candidate_ms"] >= max(10, .2 * cut["baseline_ms"])
                for cuts in comparable for cut in cuts):
            status = "matched_stale_decodes_shorter"
    deltas = {name: round(median(b[name] - a[name] for a, b, _ in pairs), 3)
              for name in ("decode_ms", "commit_to_final_ms", "final_decode_ms", "partials")}
    report(mode=mode, status=status, exact_finals=exact, matched_pairs=len(comparable),
           trials=len(pairs), candidate_minus_baseline_median=deltas)
    return exact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "clip"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=2, choices=range(1, 5))
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    os.umask(0o077)
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGALRM):
        signal.signal(sig, pg.interrupted)
    signal.alarm(120 + args.repeats * 100)
    audio = recording(args.clip)
    results = {mode: [] for mode in MODES}
    with tempfile.TemporaryDirectory(dir="/root") as temp, ExitStack() as stack:
        servers, hashes = {}, {}
        for arm, slot in zip(ARMS, ("base", "wide")):
            servers[arm], hashes[arm] = launch(stack, getattr(args, arm), slot, Path(temp))
        wire.require(hashes["baseline"] != hashes["candidate"])
        report(status="ready", gateway_sha256=hashes)
        sequence = 0
        for repeat in range(args.repeats):
            for mode in MODES:
                sequence += 1
                run = {}
                for arm in (ARMS if repeat % 2 == 0 else ARMS[::-1]):
                    try:
                        run[arm] = trial(servers[arm], audio, mode, sequence)
                    except Exception as exc:
                        proc, _, _, _, path = servers[arm]
                        report(mode=mode, repeat=repeat + 1, arm=arm, error=type(exc).__name__,
                               cause=type(exc.__cause__).__name__,
                               gateway_exit=proc.poll(), trace_bytes=path.stat().st_size if path.exists() else 0)
                        raise
                    report(mode=mode, repeat=repeat + 1, arm=arm, **run[arm][0])
                a, ac = run["baseline"]
                b, bc = run["candidate"]
                cuts = [dict(samples=n, baseline_ms=ac[n], candidate_ms=bc[n])
                        for n in sorted(ac.keys() & bc.keys())]
                results[mode].append((a, b, cuts))
                report(mode=mode, repeat=repeat + 1, matched_stale=cuts)
    passed = [summarize(mode, results[mode]) for mode in MODES]
    return int(not all(passed))


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (Exception, KeyboardInterrupt) as exc:
        line, frame = 0, exc.__traceback__
        while frame:
            if frame.tb_frame.f_code.co_filename == __file__:
                line = frame.tb_lineno
            frame = frame.tb_next
        report(status="failed", line=line)
        sys.exit(1)
