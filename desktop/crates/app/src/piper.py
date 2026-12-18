"""Optional isolated Piper worker. Framing is [u32 LE length][payload]."""
import io
import json
import struct
import sys
from time import perf_counter

started = perf_counter()

import numpy as np
import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice

model = sys.argv[1]
threads = int(sys.argv[2])
if not 1 <= threads <= 8:
    raise ValueError("Invalid CPU thread count")
options = ort.SessionOptions()
options.intra_op_num_threads = threads
options.inter_op_num_threads = 1
with open(model + ".json", encoding="utf8") as config:
    voice = PiperVoice(
        config=PiperConfig.from_dict(json.load(config)),
        session=ort.InferenceSession(model, options, providers=["CPUExecutionProvider"]),
    )

loaded = perf_counter()
if "--warm" in sys.argv[3:]:
    for preview in voice.synthesize("Ready."):
        del preview
if "--profile" in sys.argv[3:]:
    elapsed = perf_counter()
    print("PIPER " + json.dumps({
        "load_ms": round((loaded - started) * 1000, 1),
        "warmup_ms": round((elapsed - loaded) * 1000, 1),
    }), file=sys.stderr, flush=True)


def encode_pcm(audio):
    # Scope interpolation arrays to one frame, including during pipe backpressure.
    samples = audio.audio_int16_array
    if not len(samples):
        return b""
    if audio.sample_rate != 24000:
        positions = np.arange(0, len(samples), audio.sample_rate / 24000)
        samples = np.interp(positions, np.arange(len(samples)), samples)
    return samples.astype("<i2", copy=False).tobytes()


# Python -u leaves stdin buffered and exposes a raw stdout. Buffer a raw
# stream exactly once. An outer reader around a buffered reader could wait
# for an entire extra block when the next frame has only a four-byte header.
source = sys.stdin.buffer
sink = sys.stdout.buffer
if isinstance(source, io.RawIOBase):
    source = io.BufferedReader(source)
if isinstance(sink, io.RawIOBase):
    sink = io.BufferedWriter(sink)
sink.write(b"RTPIPER1")
sink.flush()
while header := source.read(4):
    size, = struct.unpack("<I", header)
    if not 0 < size <= 16384:
        raise ValueError("Invalid phrase length")
    phrase = source.read(size)
    if len(phrase) != size:
        raise EOFError("Incomplete phrase")
    for audio in voice.synthesize(phrase.decode("utf8")):
        pcm = encode_pcm(audio)
        # A for-loop keeps the previous item alive while asking for the
        # next one. Drop it before the worker can start another inference.
        del audio
        if not pcm:
            continue
        sink.write(struct.pack("<I", len(pcm)))
        sink.write(pcm)
        sink.flush()
        del pcm
    del phrase
    sink.write(bytes(4))
    sink.flush()
