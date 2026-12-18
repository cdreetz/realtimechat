"""Opt-in private H200 overlap and cancellation regression, Linux loopback only.

    python -I -B tests/vision_overlap.py --repeats 5
    python -I -B tests/vision_overlap.py --capture-seed /root/rt/overlap.seed
    python -I -B tests/vision_overlap.py --load-seed /root/rt/overlap.seed --seed-sha256 HEX

Use only this isolated test's own synthetic files. Pin HEX to pcm_sha256
from the capture report, including on an ASR miss. Files are tagged and
not raw audio. Use an absolute, unused path in a private 0700 directory.
No file is created by default. Replay keeps the concurrent TTS request.

Use the gateway_vision.py venv and an otherwise idle private vision service.
No screens, audio devices, actions or persistent tasks. Overlap measures HTTP
and WebSocket request lifetimes, not simultaneous CUDA kernel execution.
"""
import argparse
import base64
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from difflib import SequenceMatcher
from hashlib import sha256
from http.client import HTTPConnection
import json
import logging
import os
from pathlib import Path
import re
import signal
import socket
import stat
import struct
import sys
from threading import Barrier, Event
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway_vision as gw
import vision_targets as targets
from hosted_vision import check_delta, expired


SEED = b"RT-vision-overlap-piper-s16le-24000-mono-v1\0" + sha256(gw.QUESTION.encode()).digest()
MIN_PCM, MAX_PCM = 28800, 240000  # 0.6 to 5 seconds


def validate_pcm(pcm):
    if (not MIN_PCM <= len(pcm) <= MAX_PCM or len(pcm) % 2
            or sum(abs(v) >= 256 for v, in struct.iter_unpack("<h", pcm)) < 240):
        raise ValueError


@contextmanager
def private_dir(path):
    if path.anchor != "/" or not path.name or ".." in path.parts:
        raise ValueError
    # Walk once with directory handles. No symlinks, even in parent paths.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open("/", flags)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700:
            raise ValueError
        yield fd
    finally:
        os.close(fd)


def check_seed(info):
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid != os.geteuid() or info.st_nlink != 1):
        raise ValueError


def capture_seed(path, pcm):
    validate_pcm(pcm)
    with private_dir(path) as folder:
        flags = os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_WRONLY
        with os.fdopen(os.open(path.name, flags, 0o600, dir_fd=folder), "wb") as stream:
            check_seed(os.fstat(stream.fileno()))
            stream.write(SEED + pcm)
            stream.flush()
            os.fsync(stream.fileno())


def load_seed(path, digest):
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError
    with private_dir(path) as folder:
        info = os.stat(path.name, dir_fd=folder, follow_symlinks=False)
        check_seed(info)
        if not MIN_PCM <= info.st_size - len(SEED) <= MAX_PCM:
            raise ValueError
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
        with os.fdopen(os.open(path.name, flags, dir_fd=folder), "rb") as stream:
            current = os.fstat(stream.fileno())
            check_seed(current)
            if not os.path.samestat(info, current):
                raise ValueError
            data = stream.read(info.st_size + 1)
    if len(data) != info.st_size or not data.startswith(SEED):
        raise ValueError
    pcm = data[len(SEED):]
    if sha256(pcm).hexdigest() != digest:
        raise ValueError
    validate_pcm(pcm)
    return pcm


def score_asr(text):
    # Keep the original normalized word match as the only success criterion.
    # Count edits between aligned runs without retaining any provider text.
    expected = gw.QUESTION.lower()
    heard = text.lower().replace("’", "'").replace("what's", "what is")
    reference, words = (re.findall("[a-z]+", s) for s in (expected, heard))
    edits = dict(substitution=0, omission=0, duplication=0, insertion=0)
    counts = Counter(words)
    for kind, a, b, c, d in SequenceMatcher(None, reference, words, autojunk=False).get_opcodes():
        if kind == "equal":
            continue
        replaced = min(b - a, d - c)
        edits["substitution"] += replaced
        edits["omission"] += b - a - replaced
        for word in words[c + replaced:d]:
            edits["duplication" if counts[word] > 1 else "insertion"] += 1
            counts[word] -= 1
    punctuation = re.findall(r"[^\w\s]", heard) != re.findall(r"[^\w\s]", expected)
    errors = [key for key, count in edits.items() if count]
    if not words:
        result = "empty"
    elif errors:
        result = errors[0] if len(errors) == 1 else "mixed"
    else:
        result = "punctuation" if punctuation else "match"
    return {"asr_match": reference == words, "asr_result": result,
            "asr_edits": edits, "asr_punctuation_changed": punctuation}


def button(jpeg, color):
    uri = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
    messages = [{"role": "system", "content": targets.PROMPT},
                {"role": "user", "content": [
                    {"type": "text", "text": f"Click the {color} button on my screen."},
                    {"type": "image_url", "image_url": {"url": uri}}]}]
    return dict(model="qwen", stream=True, messages=messages,
                rt_private_vision=True, max_completion_tokens=128)


@contextmanager
def posted(auth, body):
    # Expose the instant the entire image has been submitted, before even
    # waiting for HTTP headers. No redirects, proxies or user-supplied URLs.
    conn = HTTPConnection(gw.HOST, gw.PORT, timeout=15)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {**auth, "Content-Type": "application/json"})
        yield conn
    finally:
        conn.close()


def image(response, start, metrics, prefix, target=None):
    assert response.status == 200
    assert response.headers.get_content_type() == "text/event-stream"
    answer, stopped = "", False
    for _ in range(512):
        line = response.readline(65536)
        assert line and len(line) < 65536
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            assert target is not None and stopped
            elapsed = gw.ms(start)
            name, center = target
            metrics[prefix + "_done_ms"] = elapsed
            metrics[prefix + "_result"] = targets.grade(answer, name, center)
            assert metrics[prefix + "_result"] == "hit"
            return
        event = json.loads(data)
        assert event["model"] == "qwen-vision"
        text, stopped = check_delta(event, stopped)
        assert all((c.get("delta") or {}).get("refusal") is None for c in event["choices"])
        answer += text
        assert len(answer.encode()) <= 512
        if text.strip() and prefix + "_first_ms" not in metrics:
            metrics[prefix + "_first_ms"] = gw.ms(start)
            if target is None:
                assert not stopped
                return
    raise AssertionError


def asr(auth, pcm, armed, gate):
    # Finish pacing just before the barrier so actual final decoding, not
    # merely a silent open microphone socket, competes with image inference.
    frame = gw.FRAME
    audio = bytes(6 * frame) + pcm + bytes((-len(pcm)) % frame + 12 * frame)
    with gw.speech(auth, "intent=transcription") as ws:
        ws.send(json.dumps({"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "asr"}, "turn_detection": None}}}}))
        pacing = monotonic()
        for offset in range(0, len(audio), frame):
            sleep(max(0, pacing + offset / 48000 - monotonic()))
            ws.send(audio[offset:offset + frame])
        armed.set()
        gate.wait()
        begin = monotonic()
        ws.send('{"type":"input_audio_buffer.commit","segment":1}')
        for index in range(64):
            event = json.loads(ws.recv(timeout=max(0, begin + 8 - monotonic())))
            assert event["type"] == "transcript" and event["segment"] == 1
            assert type(event["final"]) is bool and isinstance(event["text"], str)
            if event["final"]:
                end = monotonic()
                return begin, end, {**score_asr(event["text"]), "asr_partials": index,
                                    "asr_commit_to_final_ms": round(1000 * (end - begin), 2)}
    raise AssertionError


def lane(auth, name, gate):
    gate.wait()
    begin = monotonic()
    if name == "tts":
        metrics = {}
        gw.voice(auth, metrics)
        metrics.pop("voice_pcm_sha256")
    else:
        metrics = gw.text(auth, name == "chat")
    return begin, monotonic(), metrics


def overlap(auth, pcm, blue, metrics):
    gate, armed = Barrier(5, timeout=15), Event()
    with ThreadPoolExecutor(4) as pool:
        jobs = {"asr": pool.submit(asr, auth, pcm, armed, gate)}
        jobs.update({name: pool.submit(lane, auth, name, gate)
                     for name in ("chat", "worker", "tts")})
        try:
            assert armed.wait(12)
            start = monotonic()
            with posted(auth, blue) as conn:
                gate.wait()
                with conn.getresponse() as response:
                    image(response, start, metrics, "vision", (targets.START, targets.CENTERS[0]))
        except BaseException:
            gate.abort()
            raise
        for name, future in jobs.items():
            metrics["stage"] = name
            begin, end, result = future.result()
            metrics.update(result)
            offset = 1000 * (begin - start)
            duration = min(metrics["vision_done_ms"], 1000 * (end - start)) - offset
            metrics[name + "_offset_ms"] = round(offset, 2)
            metrics[name + "_overlap_ms"] = round(duration, 2)
            assert offset >= 0 and duration > 0


def cancel(auth, blue, green, metrics):
    start = monotonic()
    with posted(auth, blue) as conn, conn.getresponse() as response:
        image(response, start, metrics, "aborted")
        # Prove the sole permit is still held before interrupting, rather
        # than accidentally measuring a completed response sitting in TCP.
        with gw.request(auth, green) as busy:
            metrics["held_status"] = busy.status
            assert busy.status == 429 and not busy.read(1)
        assert conn.sock is not None and not response.will_close
        conn.sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        cut = monotonic()
        response.close()
        conn.close()
    # Retry only explicit capacity refusals. An accepted request must
    # finish with the other label and point, never a stale blue prediction.
    metrics["stage"] = "reacquire"
    for attempt in range(41):
        issued = gw.ms(cut)
        if issued > 1000:
            break
        with gw.request(auth, green) as fresh:
            if fresh.status == 200:
                metrics.update(reacquire_429s=attempt, accepted_post_ms=issued,
                               reacquire_headers_ms=gw.ms(cut))
                image(fresh, cut, metrics, "fresh", (targets.EDIT, targets.CENTERS[1]))
                return
            assert fresh.status == 429 and not fresh.read(1)
        sleep(0.01)
    raise AssertionError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=1, choices=range(1, 21))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--capture-seed", type=Path)
    mode.add_argument("--load-seed", type=Path)
    parser.add_argument("--seed-sha256")
    args = parser.parse_args()
    if (args.load_seed is None) != (args.seed_sha256 is None):
        parser.error("--load-seed and --seed-sha256 must be used together")
    logging.disable(logging.CRITICAL)
    report = {"passed": False, "stage": "fixture", "runs": []}
    try:
        if not __debug__ or sys.platform != "linux":
            raise RuntimeError
        signal.signal(signal.SIGALRM, expired)
        pcm = None
        if args.load_seed:
            report["stage"] = "seed_load"
            signal.alarm(5)
            pcm = load_seed(args.load_seed, args.seed_sha256)
            signal.alarm(0)
            report["seed_source"] = "replay"
        _, jpeg, _, _ = targets.fixtures(False)[0]
        blue, green = button(jpeg, "blue"), button(jpeg, "green")
        report["stage"] = "health"
        signal.alarm(435)
        auth = gw.ready(private=True)
        report["stage"] = "synthetic_audio"
        signal.alarm(25)
        # Hold input constant across all repeats, independent of live TTS.
        if pcm is None:
            pcm = gw.voice(auth, {})
            report["seed_source"] = "piper"
        report["pcm_sha256"] = sha256(pcm).hexdigest()
        if args.capture_seed:
            report["stage"] = "seed_capture"
            capture_seed(args.capture_seed, pcm)
            report["seed_captured"] = True
        report["stage"] = "runs"
        for _ in range(args.repeats):
            signal.alarm(75)
            row = {"stage": "overlap"}
            report["runs"].append(row)
            overlap(auth, pcm, blue, row)
            row["stage"] = "cancel"
            cancel(auth, blue, green, row)
            # A bad acoustic match is a failed trial, but still retain the
            # independent cancellation result for this exact run.
            row["stage"] = "passed" if row["asr_match"] else "asr_mismatch"
        passed = all(row["stage"] == "passed" for row in report["runs"])
        report.update(passed=passed, stage="passed" if passed else "asr_mismatch")
    except (Exception, KeyboardInterrupt) as exc:
        # No provider bodies, credentials or raw tracebacks in the report.
        report["failure_type"] = type(exc).__name__
    finally:
        signal.alarm(0)
    print(json.dumps(report, separators=(",", ":")))
    return int(not report["passed"])


if __name__ == "__main__":
    sys.exit(main())
