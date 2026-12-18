"""Optional isolated Piper worker. Framing is [u32 LE length][payload]."""
import io
import json
import struct
import sys
from contextlib import nullcontext, redirect_stdout
from tempfile import TemporaryDirectory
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
cuda = "--cuda" in sys.argv[3:]
frame_ack = "--frame-ack" in sys.argv[3:]


def ran_on_cuda(event):
    args = event.get("args", {})
    return (event.get("cat") == "Node" and args.get("provider") == "CUDAExecutionProvider"
            and args.get("op_name") in ("Conv", "ConvTranspose", "FusedConv"))


# ORT can register the CUDA provider, fail to load a driver, then silently
# start a CPU session. Verify real CUDA work on fixed synthetic input before
# accepting text. Only this startup check is profiled, never user phrases.
with (TemporaryDirectory(prefix="rt-voice-") if cuda else nullcontext()) as directory:
    if cuda:
        if "CUDAExecutionProvider" not in ort.get_available_providers():
            raise RuntimeError("Missing ONNX Runtime CUDA provider")
        if hasattr(ort, "preload_dlls"):
            with redirect_stdout(sys.stderr):
                ort.preload_dlls(directory="")
        options.enable_profiling = True
        options.profile_file_prefix = directory + "/startup"
        # Sentence lengths vary constantly. Exhaustive convolution tuning
        # on every new shape can cost more than a second per phrase.
        session = ort.InferenceSession(
            model, options, providers=["CUDAExecutionProvider"],
            provider_options=[{"cudnn_conv_algo_search": "HEURISTIC"}],
        )
        session.disable_fallback()
        if session.get_providers()[:1] != ["CUDAExecutionProvider"]:
            raise RuntimeError("CUDA session unavailable")
    else:
        session = ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])
    with open(model + ".json", encoding="utf8") as config:
        voice = PiperVoice(config=PiperConfig.from_dict(json.load(config)), session=session)

    loaded = perf_counter()
    if cuda or "--warm" in sys.argv[3:]:
        samples = 0
        for preview in voice.synthesize("Ready."):
            samples += len(preview.audio_int16_array)
            del preview
        if cuda:
            with open(session.end_profiling(), encoding="utf8") as trace:
                if not samples or not any(map(ran_on_cuda, json.load(trace))):
                    raise RuntimeError("No CUDA synthesis detected")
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
if cuda:
    sink.write(b"RTCUDAV1")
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
        if frame_ack:
            # The supervisor consumes the complete frame, even on Stop.
            # Its acknowledgement belongs only to this sentence.
            ack = source.read(1)
            if ack == b"\x00":
                break
            if ack != b"\x01":
                raise EOFError("Invalid frame acknowledgement")
    del phrase
    sink.write(bytes(4))
    sink.flush()
