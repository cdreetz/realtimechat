"""Opt-in private H200 overlap and cancellation regression, Linux loopback only.

    python -I -B tests/vision_overlap.py --repeats 5

Use the gateway_vision.py venv and an otherwise idle private vision service.
No screens, audio devices, actions or persistent tasks. Overlap measures HTTP
and WebSocket request lifetimes, not simultaneous CUDA kernel execution.
"""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from http.client import HTTPConnection
import json
import logging
from pathlib import Path
import re
import signal
import socket
import struct
import sys
from threading import Barrier, Event
from time import monotonic, sleep

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway_vision as gw
import vision_targets as targets
from hosted_vision import check_delta, expired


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
                heard = event["text"].lower().replace("’", "'").replace("what's", "what is")
                match = re.findall("[a-z]+", heard) == re.findall("[a-z]+", gw.QUESTION.lower())
                return begin, end, {"asr_match": match, "asr_partials": index,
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
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    report = {"passed": False, "stage": "fixture", "runs": []}
    try:
        if not __debug__ or sys.platform != "linux":
            raise RuntimeError
        signal.signal(signal.SIGALRM, expired)
        _, jpeg, _, _ = targets.fixtures(False)[0]
        blue, green = button(jpeg, "blue"), button(jpeg, "green")
        report["stage"] = "health"
        signal.alarm(435)
        auth = gw.ready(private=True)
        report["stage"] = "synthetic_audio"
        signal.alarm(25)
        # Hold input constant across all repeats, independent of live TTS.
        seed = {}
        pcm = gw.voice(auth, seed)
        report["pcm_sha256"] = seed["voice_pcm_sha256"]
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
