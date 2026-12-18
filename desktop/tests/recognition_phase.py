"""Compare two synthetic Piper clips at four fractional frame offsets.

Run on an isolated private Linux gateway, with the gateway_vision.py test
dependencies. The stored seed and its independently pinned PCM digest come
from vision_overlap.py. No microphone, screenshots or host actions.
"""
import argparse
from hashlib import sha256
import json
import logging
from pathlib import Path
import signal
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gateway_vision as gw
import placement_relay as relay
import vision_overlap as overlap

SHIFTS = (0, 5, 10, 15)


def align(pcm, shift):
    if shift not in SHIFTS:
        raise ValueError
    # Move only zeros from the added trailing silence to the leading pad.
    # Preserve every sample, the number of sends and the commit deadline.
    pad = (-len(pcm)) % gw.FRAME
    advance = shift * 48
    return bytes(6 * gw.FRAME + advance) + pcm + bytes(pad + 12 * gw.FRAME - advance)


def measure(auth, audio):
    with gw.speech(auth, "intent=transcription") as ws:
        ws.send(json.dumps(relay.UPDATE))
        start = time.monotonic()
        for i in range(0, len(audio), gw.FRAME):
            time.sleep(max(0, start + i / 48000 - time.monotonic()))
            ws.send(audio[i:i + gw.FRAME])
        commit = time.monotonic()
        ws.send(json.dumps(relay.COMMIT))
        for j in range(64):
            event = relay.message(ws.recv(timeout=3).encode("utf-8"))
            relay.validate_transcript(event, len(audio) // 2)
            if event["final"]:
                return dict(partials=j, ms=gw.ms(commit), **overlap.score_asr(event["text"]))
        raise ValueError


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--load-seed", type=Path, required=True)
    parser.add_argument("--seed-sha256", required=True)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if not __debug__ or sys.platform != "linux":
        return 2
    signal.alarm(90)
    stage = "seed"
    try:
        stored = overlap.load_seed(args.load_seed, args.seed_sha256)
        stage = "setup"
        auth = gw.ready(private=True)
        fresh = gw.voice(auth, {})
        overlap.validate_pcm(fresh)
        for arm, pcm in [("stored", stored), ("fresh", fresh)]:
            stage = arm
            for shift in SHIFTS + SHIFTS[::-1]:
                audio = align(pcm, shift)
                row = measure(auth, audio)
                print(json.dumps(dict(arm=arm, shift_ms=shift, sha=sha256(pcm).hexdigest(),
                                      bytes=len(audio), **row)), flush=True)
    except (Exception, KeyboardInterrupt):
        print(json.dumps(dict(failed=stage)))
        return 1
    finally:
        signal.alarm(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
