"""Optional isolated Piper worker. Framing is [u32 LE length][payload]."""
import json
import struct
import sys

import numpy as np
import onnxruntime as ort
from piper_tts import PiperConfig, PiperVoice

model = sys.argv[1]
options = ort.SessionOptions()
options.intra_op_num_threads = 2
options.inter_op_num_threads = 1
with open(model + ".json", encoding="utf8") as config:
    voice = PiperVoice(
        config=PiperConfig.from_dict(json.load(config)),
        session=ort.InferenceSession(model, options, providers=["CPUExecutionProvider"]),
    )

source = sys.stdin.buffer
sink = sys.stdout.buffer
while header := source.read(4):
    size, = struct.unpack("<I", header)
    if not 0 < size <= 16384:
        raise ValueError("Invalid phrase length")
    for audio in voice.synthesize(source.read(size).decode("utf8")):
        samples = audio.audio_int16_array
        if not len(samples):
            continue
        if audio.sample_rate != 24000:
            positions = np.arange(0, len(samples), audio.sample_rate / 24000)
            samples = np.interp(positions, np.arange(len(samples)), samples)
        pcm = samples.astype("<i2", copy=False).tobytes()
        sink.write(struct.pack("<I", len(pcm)))
        sink.write(pcm)
        sink.flush()
    sink.write(bytes(4))
    sink.flush()
