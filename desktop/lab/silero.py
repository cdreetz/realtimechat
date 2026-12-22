"""Isolated VAD model only. Rust owns all decisions and speech buffering."""
import os
import sys
import struct

output = os.fdopen(os.dup(1), "wb")
os.dup2(2, 1)
import torch
import silero_vad

torch.set_num_threads(1)
vad = silero_vad.load_silero_vad()
output.write(b"VAD1")
output.flush()
with torch.inference_mode():
    while raw := sys.stdin.buffer.read(2048):
        if len(raw) != 2048:
            break
        data = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        if data[0].isnan():
            vad.reset_states()
            continue
        output.write(struct.pack("<f", vad(data, 16000).item()))
        output.flush()
