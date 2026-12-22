"""Offline CUDA Kokoro worker. Binary output is reserved for the supervisor."""
import io
import os
import struct
import sys

# Isolate third-party progress output, including native writes to fd 1.
sink = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
source = sys.stdin.buffer
if isinstance(source, io.RawIOBase):
    source = io.BufferedReader(source)

import numpy as np
import torch
from kokoro import KPipeline

VOICES = ("af_heart", "af_bella", "af_sarah", "af_sky", "am_michael", "am_adam")


def frames(pipeline, text, voice, speed=1.0):
    for _, _, audio in pipeline(text, voice=voice, speed=speed):
        if audio is None:
            continue
        if torch.is_tensor(audio):
            audio = audio.detach().float().cpu().numpy()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if not audio.size:
            continue
        if not np.isfinite(audio).all():
            raise ValueError("Nonfinite audio")
        # Kokoro-82M provides 24 kHz mono float samples.
        yield np.rint(np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


@torch.inference_mode()
def run():
    if not torch.cuda.is_available():
        raise RuntimeError("Kokoro requires CUDA")
    pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cuda")
    if not next(pipeline.model.parameters()).is_cuda:
        raise RuntimeError("Model was not loaded on CUDA")
    # Require a real nonsilent synthesis and CUDA work beyond resident weights.
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    audible = False
    for pcm in frames(pipeline, "Ready.", VOICES[0]):
        audible |= bool(np.any(np.frombuffer(pcm, dtype="<i2")))
    torch.cuda.synchronize()
    if not audible or torch.cuda.max_memory_allocated() <= before:
        raise RuntimeError("No CUDA synthesis detected")
    sink.write(b"RTKOKOV1RTCUDAV1")
    sink.flush()
    while header := source.read(4):
        size, = struct.unpack("<I", header)
        if not 0 < size <= 16384 + 32:
            raise ValueError("Invalid request size")
        data = source.read(size)
        if len(data) != size:
            raise EOFError("Truncated request")
        raw, rate, phrase = data.split(b"\0", 2)
        speed = float(rate)
        voice = raw.decode("ascii")
        if not 0.65 <= speed <= 1.5 or voice not in VOICES or not 0 < len(phrase) <= 16384 or b"\0" in phrase:
            raise ValueError("Invalid voice request")
        for pcm in frames(pipeline, phrase.decode("utf8"), voice, speed):
            sink.write(struct.pack("<I", len(pcm)))
            sink.write(pcm)
            sink.flush()
            ack = source.read(1)
            if ack == b"\x00":
                break
            if ack != b"\x01":
                raise EOFError("Invalid frame acknowledgement")
        sink.write(bytes(4))
        sink.flush()


run()
