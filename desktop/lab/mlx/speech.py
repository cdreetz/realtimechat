"""In-process Mac speech back end for the existing Voice Lab wire protocol."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, suppress
import hmac
import json
import math
import os
from pathlib import Path
import tempfile

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

VOICES = ("af_heart", "af_bella", "af_sarah", "af_sky", "am_michael", "am_adam")
ASR = "/v1/realtime?intent=transcription"
TTS = "/v1/realtime?model=voice"
RATE = 24000


class Speech:
    """One Metal execution thread. Do not run inference on the socket loop."""
    def __init__(self, root, short_dir):
        import espeakng_loader
        import mlx.core as mx
        import mlx_whisper
        from mlx_audio.tts.utils import load_model
        import numpy as np
        from scipy.signal import resample_poly

        if not mx.metal.is_available():
            raise RuntimeError("Voice Lab MLX needs an Apple GPU")
        mx.set_default_device(mx.gpu)
        mx.set_cache_limit(256 * 1024**2)
        self.mx, self.np = mx, np
        self.whisper, self.resample = mlx_whisper, resample_poly
        # espeak-ng has a short internal path buffer. Keep its bundled data
        # reachable even when the project is installed under a long path.
        (short_dir / "espeak-ng-data").symlink_to(espeakng_loader.get_data_path())
        os.environ["ESPEAK_DATA_PATH"] = str(short_dir)
        self.asr = str(root / "whisper-large-v3-turbo")
        self.tts = load_model(str(root / "Kokoro-82M-bf16"))
        for voice in VOICES:
            if not (root / "Kokoro-82M-bf16" / "voices" / (voice + ".safetensors")).is_file():
                raise FileNotFoundError("Incomplete Kokoro voice pack")
        warm = next(self.audio("Please open the blue window.", VOICES[0], 1.0))
        if "blue window" not in self.decode(warm).lower():
            raise RuntimeError("MLX speech self-test failed")

    def audio(self, text, voice, speed):
        np = self.np
        for segment in self.tts.generate(text=text, voice=voice, speed=speed, lang_code="a"):
            samples = np.asarray(segment.audio.astype(self.mx.float32)).reshape(-1)
            if segment.sample_rate != RATE or not samples.size or not np.isfinite(samples).all():
                raise ValueError("Invalid Kokoro samples")
            yield np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()

    def decode(self, pcm):
        audio = self.np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768
        mono = self.resample(audio, 2, 3).astype("float32")
        result = self.whisper.transcribe(
            mono, path_or_hf_repo=self.asr, language="en", temperature=0.0,
            condition_on_previous_text=False, without_timestamps=True, verbose=None,
            sample_len=min(224, 24 + len(mono) // 1600))
        return result["text"].strip()


async def transcribe(ws, run, speech):
    raw = await ws.recv()
    if not isinstance(raw, str):
        raise ValueError
    settings = json.loads(raw)
    if settings.get("type") != "session.update" or settings["session"]["audio"]["input"]["format"] != {
        "type": "audio/pcm", "rate": RATE
    }:
        raise ValueError
    pcm = bytearray()
    last = 0
    partial = None

    async def preview(data):
        text = await run(speech.decode, data)
        if text:
            await ws.send(json.dumps(dict(type="transcript", text=text, final=False)))

    try:
        async for data in ws:
            if isinstance(data, str):
                if json.loads(data).get("type") != "input_audio_buffer.commit" or not pcm:
                    raise ValueError
                break
            if not data or len(data) % 2 or len(pcm) + len(data) > 2 * RATE * 25:
                raise ValueError
            pcm.extend(data)
            # Commit and cancellation always bypass the partial cadence.
            # Keep at most one partial in flight, never a backlog of old cuts.
            if partial is not None and partial.done():
                partial.result()
                partial = None
            if partial is None and len(pcm) >= RATE * 1.2 and len(pcm) - last >= RATE:
                last = len(pcm)
                partial = asyncio.create_task(preview(bytes(pcm)))
        else:
            return
    finally:
        if partial is not None:
            partial.cancel()
            with suppress(asyncio.CancelledError, ConnectionClosed):
                await partial
    result = await run(speech.decode, bytes(pcm))
    await ws.send(json.dumps(dict(type="transcript", text=result, final=True)))


async def speak(ws, run, speech):
    async for raw in ws:
        if not isinstance(raw, str):
            raise ValueError
        msg = json.loads(raw)
        text, voice, speed = msg["text"], msg["voice"], msg.get("speed", 1.0)
        if (msg["type"] != "speak" or voice not in VOICES or not isinstance(text, str)
                or not 0 < len(text.encode()) <= 16384 or not math.isfinite(speed)
                or not 0.65 <= speed <= 1.5):
            raise ValueError
        chunks = speech.audio(text, voice, speed)
        while (pcm := await run(next, chunks, None)) is not None:
            await ws.send(pcm)
        await ws.send('{"type":"done"}')


@asynccontextmanager
async def gateway(root, key):
    loop = asyncio.get_running_loop()
    with tempfile.TemporaryDirectory(dir="/tmp", prefix="vl-") as folder, ThreadPoolExecutor(1) as pool:
        async def run(fn, *args):
            return await loop.run_in_executor(pool, fn, *args)

        speech = await run(Speech, root, Path(folder))

        def authenticate(connection, request):
            header = request.headers.get_all("Authorization")
            if (request.path not in (ASR, TTS) or "Origin" in request.headers or len(header) != 1
                    or not hmac.compare_digest(header[0].encode(), ("Bearer " + key).encode())):
                return connection.respond(403, "Forbidden\n")

        async def handle(ws):
            try:
                if ws.request.path == ASR:
                    await transcribe(ws, run, speech)
                else:
                    await speak(ws, run, speech)
            except ConnectionClosed:
                pass
            except Exception:
                await ws.close(1011, "Local speech failed")

        async with serve(handle, "127.0.0.1", 0, process_request=authenticate, ping_interval=None,
                         compression=None, max_size=65536, close_timeout=1) as server:
            yield server.sockets[0].getsockname()[1], speech, run
