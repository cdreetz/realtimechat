"""Synthetic speech through real Voice Lab sockets. No Mac controls or mic."""
import asyncio
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.signal import resample_poly
from websockets.asyncio.client import connect
from websockets.exceptions import InvalidStatus

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import client, ROOT
from speech import VOICES


async def test():
    live = "--chat" in sys.argv
    key = os.environ.pop("OPENAI_API_KEY_RT", "") if live else "offline-test-only"
    binary = ROOT / "rt-lab"
    if not binary.exists():
        binary = ROOT / "target/debug/rt-lab"
    start = perf_counter()
    async with client(key, binary) as (rust, port, token, speech, run):
        print("Warm-up ms", round(1000*(perf_counter()-start)))
        url, origin = f"ws://127.0.0.1:{port}/ws", f"http://127.0.0.1:{port}"
        try:
            async with connect(url, origin=origin, subprotocols=["lab","invalid"]):
                raise AssertionError("Missing launch check")
        except InvalidStatus as e:
            assert e.response.status_code == 403
        async with connect(url, origin=origin, subprotocols=["lab",token]) as ws:
            async def recv():
                data = await asyncio.wait_for(ws.recv(), 20)
                if isinstance(data, bytes):
                    return {"type": "audio", "bytes": len(data)}
                msg = json.loads(data)
                assert msg["type"] != "error", msg.get("text")
                return msg

            ready = await recv()
            print(ready["asr"],ready["tts"],ready["model"])
            assert ready["type"] == "ready" and ready["model"] == "gpt-6.2-sol"
            assert all(i.startswith("gpt-") for i in ready["models"]) and ready["tuning"]["barge"]
            for v in VOICES:
                cfg = dict(ready["tuning"],type="settings",voice=v)
                await ws.send(json.dumps(cfg))
                while (await recv())["type"] != "settings":
                    pass
                await ws.send(json.dumps(dict(type="sample",text="Can you erase the drawing?")))
                audio = 0
                first = None
                while True:
                    msg = await recv()
                    if msg["type"] == "audio":
                        audio += msg["bytes"]
                    if msg.get("event") == "first_audio":
                        first = msg["ms"]
                    if msg["type"] == "answer_done":
                        break
                assert audio and first is not None
                print(v, "first audio",first,"ms",audio,"bytes")
            if not live:
                return
            await ws.send(json.dumps({"type":"mic","active":True}))
            for phrase in ("Can you erase the drawing?", "What is three plus four? Just the number."):
                pcm = await run(next, speech.audio(phrase, "af_heart", 1.0))
                audio = resample_poly(np.frombuffer(pcm,dtype="<i2").astype("float32")/32768,2,3)
                raw = np.pad(audio,(5120,16000)).astype("<f4").tobytes()
                partials, samples = 0, 0
                stamps = {}
                transcript = None
                # Feed in paced 32 ms microphone frames, separate from reading responses.
                async def play():
                    start = perf_counter()
                    for i in range(0,len(raw),2048):
                        await asyncio.sleep(max(0,start+i/64000-perf_counter()))
                        await ws.send(raw[i:i+2048])
                feeder = asyncio.create_task(play())
                while True:
                    event = await recv()
                    if event["type"] == "transcript":
                        transcript = event["text"]
                    if event["type"] == "timing":
                        stamps[event["event"]] = event["ms"]
                    if event["type"] == "partial":
                        partials += 1
                    if event["type"] == "audio":
                        samples += event["bytes"]
                    if event["type"] == "answer_done":
                        break
                await feeder
                print(transcript,"partials",partials,"response audio",samples,"stages",stamps)
                assert samples and partials and "asr_final" in stamps
                if "drawing" in phrase:
                    assert "erase the drawing" in transcript.lower()
    assert rust.returncode == 0


if __name__ == "__main__":
    asyncio.run(test())
    print("PASS")
