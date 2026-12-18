"""Acceptance check for the default bootstrapped Prime CUDA package.

From desktop/ on its Linux host, use a Python 3.10+ venv with websockets>=15:
    python -I -B tests/gateway_vision.py
    python -I -B tests/gateway_vision.py --private-vision

Waits up to four minutes for bootstrap (seven with private vision).
The private run requires the vision profile, reads a pinned synthetic card
alongside both text requests and speech, and refuses images on the worker.
No environment credentials, external
URLs, personal data, audio devices, real screenshots or persisted jobs.
With --diagnose-asr, replay a mismatch on fresh sockets at two offsets. A
match on replay never changes the outcome of the measured first attempt.
"""
import argparse
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
import json
import logging
import os
from pathlib import Path
import re
import socket
import sys
from time import monotonic, sleep

from websockets.sync.client import connect

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "packaging/prime"))
from supervisor import ConfigurationError, read_token
sys.path.insert(0, str(HERE))
from hosted_vision import card, read_answer

HOST, PORT = "127.0.0.1", 9041
QUESTION = "What is the capital of France?"
FRAME = 960  # 20 ms of mono 24 kHz PCM16


def ms(start):
    return round(1000 * (monotonic() - start), 2)


@contextmanager
def request(auth, body=None):
    # HTTPConnection uses a direct TCP socket and never follows redirects.
    conn = HTTPConnection(HOST, PORT, timeout=3 if body is None else 15)
    try:
        if body is None:
            conn.request("GET", "/v1/health", headers=auth)
        else:
            conn.request("POST", "/v1/chat/completions", json.dumps(body),
                         {**auth, "Content-Type": "application/json"})
        with conn.getresponse() as response:
            yield response
    finally:
        conn.close()


def ready(private=False):
    path = Path.home() / "rt/gateway.token"
    # Reuse the launcher's owner, permissions, regular file and O_NOFOLLOW
    # checks. Only the path goes into this process's environment.
    os.environ["RT_GATEWAY_TOKEN_FILE"] = str(path)
    deadline = monotonic() + (420 if private else 240)
    prefix = "prime-vision-" if private else "prime-"
    while monotonic() < deadline:
        try:
            auth = {"Authorization": "Bearer " + read_token()}
            with request(auth) as response:
                if response.status == 200:
                    health = json.loads(response.read(4096))
                    # Both managed local profiles require distinct local
                    # chat and worker endpoints, CUDA, Whisper and Piper.
                    assert health["profile"] in (prefix + "small-en-v1", prefix + "base-en-v1")
                    assert health["status"] == "ready" and health["model"] == "qwen"
                    assert health["server_tasks"] is True
                    return auth
                assert response.status == 503
        except ConfigurationError:
            if os.path.lexists(path):
                raise
        except (OSError, HTTPException):
            pass
        sleep(1)
    raise TimeoutError


def images(auth, metrics, private=False):
    messages = card()
    for stream, role in ((False, "worker"), (True, "chat")):
        body = dict(model="qwen", stream=stream, messages=messages, max_completion_tokens=768)
        if private:
            if stream:
                with request(auth, body) as refused:
                    metrics["unbound_image_status"] = refused.status
                    assert refused.status == 400 and not refused.read(1)
            body["rt_private_vision"] = True
        start = monotonic()
        with request(auth, body) as response:
            metrics[f"{role}_image_status"] = response.status
            if private and stream:
                assert response.status == 200
                assert response.headers.get_content_type() == "text/event-stream"
                metrics["vision"] = read_answer(response, start, expected_model="qwen-vision")
                continue
            # A gateway validation refusal is an empty 400. Forwarded
            # upstream errors become 502 or 429 and must fail the check.
            assert response.status == 400 and not response.read(1)


def text(auth, stream):
    question = QUESTION if stream else "What is the capital of Japan?"
    messages = [{"role": "system", "content": "Reply with only the city name."},
                {"role": "user", "content": question}]
    start = monotonic()
    with request(auth, dict(model="qwen", stream=stream, messages=messages,
                            max_completion_tokens=64)) as response:
        assert response.status == 200
        if not stream:
            assert response.headers.get_content_type() == "application/json"
            choice = json.loads(response.read(65536))["choices"][0]
            assert choice["finish_reason"] == "stop" and "tokyo" in choice["message"]["content"].lower()
            return {"worker_complete_ms": ms(start)}
        assert response.headers.get_content_type() == "text/event-stream"
        first, answer, stopped = None, "", False
        for _ in range(256):
            line = response.readline(65536)
            assert line and len(line) < 65536
            if not line.startswith(b"data:"):
                continue
            value = line[5:].strip()
            if value == b"[DONE]":
                assert stopped and first is not None and "paris" in answer.lower()
                return {"chat_first_text_ms": first, "chat_complete_ms": ms(start)}
            event = json.loads(value)
            assert "error" not in event
            for choice in event["choices"]:
                delta = choice.get("delta", {})
                assert not delta.get("tool_calls")
                chunk = delta.get("content") or ""
                if first is None and chunk.strip():
                    first = ms(start)
                answer += chunk
                stopped |= choice.get("finish_reason") == "stop"
    raise AssertionError


@contextmanager
def speech(auth, query):
    # A pre-connected socket also prevents an HTTP redirect from moving
    # the private Authorization header to another host.
    with socket.create_connection((HOST, PORT), timeout=3) as raw:
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        with connect(f"ws://{HOST}:{PORT}/v1/realtime?{query}", sock=raw, proxy=None,
                     additional_headers=auth, open_timeout=4, close_timeout=1,
                     compression=None, max_size=32768, max_queue=32) as ws:
            yield ws


def voice(auth, metrics):
    pcm = bytearray()
    with speech(auth, "model=voice") as ws:
        start = monotonic()
        ws.send(json.dumps({"type": "speak", "text": QUESTION}))
        while True:
            frame = ws.recv(timeout=max(0, start + 15 - monotonic()))
            if isinstance(frame, str):
                assert json.loads(frame) == {"type": "done"}
                metrics["voice_complete_ms"] = ms(start)
                break
            assert frame and not len(frame) % 2 and len(pcm) + len(frame) <= 240000
            if not pcm:
                metrics["voice_first_pcm_ms"] = ms(start)
            pcm.extend(frame)
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    assert sum(abs(v) >= 256 for v in samples) >= 240
    metrics["voice_pcm_bytes"] = len(pcm)
    # Piper can render different audio from identical prompts. Recognizer
    # comparisons need the exact input, even on a failed round trip.
    metrics["voice_pcm_sha256"] = sha256(pcm).hexdigest()
    return bytes(pcm)


def transcribe(auth, pcm, metrics, *, lead=6):
    # Re-use the actual synthesized question. Pace the exact PCM at real
    # time to stay within the bounded two-second pending audio buffer.
    audio = bytes(lead * FRAME) + pcm + bytes((-len(pcm)) % FRAME + 12 * FRAME)
    with speech(auth, "intent=transcription") as ws:
        ws.send(json.dumps({"type": "session.update", "session": {
            "type": "transcription", "audio": {"input": {
                "format": {"type": "audio/pcm", "rate": 24000},
                "transcription": {"model": "asr"}, "turn_detection": None,
            }}}}))
        start = monotonic()
        for offset in range(0, len(audio), FRAME):
            sleep(max(0, start + offset / 48000 - monotonic()))
            ws.send(audio[offset:offset + FRAME])
        commit = monotonic()
        ws.send('{"type":"input_audio_buffer.commit","segment":1}')
        for index in range(64):
            event = json.loads(ws.recv(timeout=max(0, commit + 8 - monotonic())))
            assert event["type"] == "transcript" and event["segment"] == 1
            assert type(event["final"]) is bool and isinstance(event["text"], str)
            if event["final"]:
                metrics["asr_commit_to_final_ms"] = ms(commit)
                metrics["asr_partials"] = index
                words = re.findall("[a-z]+", event["text"].lower().replace("’", "'").replace("what's", "what is"))
                expected = re.findall("[a-z]+", QUESTION.lower())
                metrics["asr_match"] = words == expected
                if not metrics["asr_match"]:
                    # Preserve omissions and repetitions without publishing
                    # arbitrary server text or weakening exact-match scoring.
                    metrics["asr_words"] = [word if word in expected else "?" for word in words[:24]]
                assert metrics["asr_match"]
                return
    raise AssertionError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--private-vision", action="store_true")
    parser.add_argument("--diagnose-asr", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    metrics = {}
    stage = "health"
    try:
        if not __debug__ or sys.platform != "linux":
            raise RuntimeError
        start = monotonic()
        auth = ready(args.private_vision)
        metrics["health_wait_ms"] = ms(start)
        with ThreadPoolExecutor(4) as pool:
            stage = "images"
            image = pool.submit(images, auth, metrics, args.private_vision)
            chat = pool.submit(text, auth, True)
            worker = pool.submit(text, auth, False)
            spoken = pool.submit(voice, auth, metrics)
            image.result()
            stage = "chat"
            metrics.update(chat.result())
            stage = "worker"
            metrics.update(worker.result())
            stage = "voice"
            pcm = spoken.result()
        stage = "asr"
        try:
            transcribe(auth, pcm, metrics)
        except AssertionError:
            if args.diagnose_asr and metrics.get("asr_match") is False:
                metrics["replays"] = []
                for lead in (6, 6, 12):
                    replay = {"lead_ms": 20 * lead}
                    metrics["replays"].append(replay)
                    try:
                        transcribe(auth, pcm, replay, lead=lead)
                    except AssertionError:
                        if replay.get("asr_match") is not False:
                            raise
            raise
    except (Exception, KeyboardInterrupt):
        print(json.dumps(dict(metrics, passed=False, stage=stage)))
        return 1
    print(json.dumps(dict(metrics, passed=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
