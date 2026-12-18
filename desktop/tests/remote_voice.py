"""Opt-in 24 kHz speech timing through an already forwarded private gateway.

Set RT_REMOTE_BASE_URL=http://127.0.0.1:PORT/v1, RT_REMOTE_MODEL and
RT_REMOTE_API_KEY in the environment. Run python3 tests/remote_voice.py.
No microphone or playback. These are client-observed timings, including the
tunnel. Recovery measures a disconnect and new audio, not server GPU idle.
"""
import argparse
from array import array
import asyncio
import inspect
import json
import logging
import os
import re
import socket
import sys
from time import perf_counter

import websockets

PHRASE = "2 plus 2 equals 4."


class Check(Exception):
    """Fixed messages only. Never report headers, wire data or provider errors."""


def settings():
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1/?", os.getenv("RT_REMOTE_BASE_URL", ""))
    if not match or int(match[1]) > 65535:
        raise Check("Use a forwarded http://127.0.0.1:PORT/v1 in RT_REMOTE_BASE_URL.")
    key = os.getenv("RT_REMOTE_API_KEY", "")
    if not re.fullmatch(r"[!-~]{16,4096}", key):
        raise Check("Set RT_REMOTE_API_KEY.")
    if not re.fullmatch(r"[A-Za-z0-9_./:-]{1,128}", os.getenv("RT_REMOTE_MODEL", "")):
        raise Check("Set RT_REMOTE_MODEL.")
    return int(match[1]), key


def ms(start, end):
    return round((end - start) * 1000, 2)


async def trial(port, key, cancel=False, restart=None):
    options = dict(open_timeout=5, close_timeout=1, compression=None, ping_interval=None,
                   max_size=32768, max_queue=32)
    params = inspect.signature(websockets.connect).parameters
    header = "additional_headers" if "additional_headers" in params else "extra_headers"
    options[header] = {"Authorization": "Bearer " + key}
    if "proxy" in params:
        options["proxy"] = None
    url = f"ws://127.0.0.1:{port}/v1/realtime?model=voice"
    # Supply the connected socket ourselves. The client cannot follow an
    # HTTP redirect by opening a new connection with our Authorization header.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as raw:
        raw.setblocking(False)
        raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        start = perf_counter()
        await asyncio.get_running_loop().sock_connect(raw, ("127.0.0.1", port))
        async with websockets.connect(url, sock=raw, **options) as ws:
            metrics = {"connect_ms": ms(start, perf_counter())}
            if restart is None:
                ping = perf_counter()
                pong = await ws.ping()
                await asyncio.wait_for(pong, 3)
                metrics["ping_rtt_ms"] = ms(ping, perf_counter())

            # Interrupt a multi-sentence phrase on its first PCM frame.
            # A normal trial and the immediate restart use one sentence.
            text = " ".join([PHRASE] * (4 if cancel else 1))
            request = json.dumps({"type": "speak", "text": text})
            sent = perf_counter()
            await ws.send(request)
            pcm = bytearray()
            while True:
                packet = await ws.recv()
                now = perf_counter()
                if isinstance(packet, str):
                    if not pcm or len(packet) > 256 or json.loads(packet) != {"type": "done"}:
                        raise Check("Missing voice response or invalid completion.")
                    metrics["complete_ms"] = ms(sent, now)
                    break
                if not packet or len(packet) % 2 or len(pcm) + len(packet) > 480000:
                    raise Check("Invalid or excessive PCM.")
                if not pcm:
                    metrics["first_pcm_ms"] = ms(sent, now)
                    if cancel:
                        stopped = perf_counter()
                        ws.transport.abort()
                        return metrics, stopped
                    if restart is not None:
                        metrics["cancel_to_first_pcm_ms"] = ms(restart, now)
                pcm.extend(packet)

    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    # At least 10 ms of signal above a small noise floor. Ignore an isolated
    # click or tiny residual noise in an otherwise silent buffer.
    if sum(abs(sample) >= 256 for sample in samples) < 240:
        raise Check("No audible PCM.")
    metrics.update(pcm_bytes=len(pcm), non_silent=True)
    return metrics


async def measure(runs):
    port, key = settings()
    regular = [await asyncio.wait_for(trial(port, key), 15) for _ in range(runs)]
    interrupted, stopped = await asyncio.wait_for(trial(port, key, cancel=True), 15)
    recovered = await asyncio.wait_for(trial(port, key, restart=stopped), 15)
    return {"trials": regular, "interrupted": interrupted, "restart": recovered}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        print(json.dumps(asyncio.run(asyncio.wait_for(measure(args.runs), 60))))
    except Check as error:
        sys.exit(str(error))
    except asyncio.TimeoutError:
        sys.exit("Remote speech benchmark timed out.")
    except Exception:
        sys.exit("Remote speech benchmark failed. Check the tunnel, credentials and gateway.")
