"""Use only a synthetic sample and a private preview helper. No live control, microphone or playback."""
import argparse
import asyncio
import hashlib
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

from providers import run_app


async def test(binary, audio):
    if not __debug__:
        raise RuntimeError("Test assertions are required")
    sample = audio.read_bytes()
    if hashlib.sha256(sample).hexdigest() != "1957b5141cb6ff1212aac760361a8fecbfeb1157e135a9043a679144627a8ed1":
        raise RuntimeError("Use the pinned synthetic arithmetic question")
    if not all(os.getenv(k) for k in ("RT_REMOTE_BASE_URL", "RT_REMOTE_MODEL", "RT_REMOTE_API_KEY")):
        raise RuntimeError("Set the remote inference connection")
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    args = SimpleNamespace(binary=str(binary.resolve(strict=True)), sample=sample,
                           isolated_x11=False, api=False, overlap_ms=650)
    with tempfile.TemporaryDirectory() as state:
        metrics = await asyncio.wait_for(run_app(args, state, False), 45)
        await asyncio.wait_for(run_app(args, state, True), 8)
        print("Remote preview passed. Two jobs recovered. Timing in milliseconds.",
              {k: round(v, 2) for k, v in metrics.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("audio", type=Path)
    options = parser.parse_args()
    asyncio.run(test(options.binary, options.audio))
