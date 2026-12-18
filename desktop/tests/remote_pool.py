"""Compare packaged helpers on an empty, private loopback gateway.

Use --baseline OLD --binary NEW --pairs 4. Each fresh helper reads the server
task list, then asks the same typed question once. No TTS, desktop, microphone,
or task mutation. Report timings only, never private headers or reply text.
"""
import argparse
import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sys
from time import monotonic

from remote_tasks_preview import Check, Timing, ms, preview, require, route, snapshot

QUESTION = "What is two plus two? Reply with just the digit."


async def ask(ws):
    await ws.send(json.dumps(dict(type="tts", enabled=False)))
    start = monotonic()
    await ws.send(json.dumps(dict(type="text", text=QUESTION, final=True)))
    return start


async def response(ws):
    first = model = None
    while True:
        packet = await asyncio.wait_for(ws.recv(), 8)
        now = monotonic()
        require(isinstance(packet, str), "Unexpected playback.")
        item = json.loads(packet)
        kind = item["type"]
        require(kind in {"state", "clear_audio", "transcript", "metric", "reply"},
                "Unexpected planner event.")
        if kind == "metric" and item.get("label") == "Model start":
            require(model is None, "Duplicate planner request.")
            model = now
        elif kind == "reply":
            require(model is not None and not item.get("interrupted"), "Invalid planner reply.")
            if not item["final"]:
                if first is None and item["text"]:
                    first = now
                continue
            require(first is not None and item["text"].strip().rstrip(".") == "4",
                    "Unexpected answer to the pinned question.")
            return model, first, now


async def measure(binary, env, expected):
    trace = Timing()
    async with route(env, trace) as target, preview(binary, target, expected, trace) as (_, ws):
        start = await ask(ws)
        model, first, done = await response(ws)
    require(len(trace.calls) == 2, "Expected exactly one task read and one planner request.")
    get, post = trace.calls
    require(not get["post"] and post["post"] and get["received"] <= trace.sync <= start
            and start <= post["request"] <= post["sent"] <= post["response"] <= first <= done
            and start <= model <= first, "Incomplete or overlapping HTTP exchanges.")
    return dict(reused=get["connection"] == post["connection"],
                sync_from_launch_ms=ms(trace.launch, trace.sync),
                get_first_byte_ms=ms(get["sent"], get["response"]),
                send_to_post_ms=ms(start, post["request"]),
                post_first_byte_ms=ms(post["sent"], post["response"]),
                first_byte_to_text_ms=ms(post["response"], first),
                first_text_ms=ms(start, first), done_ms=ms(start, done))


async def compare(args):
    env = {k: os.getenv(k, "") for k in ("RT_REMOTE_BASE_URL", "RT_REMOTE_API_KEY", "RT_REMOTE_MODEL")}
    require(re.fullmatch(r"http://127\.0\.0\.1:[1-9][0-9]{0,4}/v1/?", env["RT_REMOTE_BASE_URL"])
            and re.fullmatch(r"[!-~]{16,4096}", env["RT_REMOTE_API_KEY"])
            and re.fullmatch(r"[A-Za-z0-9._/:-]{1,128}", env["RT_REMOTE_MODEL"]),
            "Use a private loopback tunnel.")
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    binaries = {"baseline": args.baseline.resolve(strict=True), "shared": args.binary.resolve(strict=True)}
    digest = {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in binaries.items()}
    require(len(set(digest.values())) == 2, "Use two different helpers.")
    view = await asyncio.to_thread(snapshot, env)
    require(not view["items"], "Use a dedicated empty queue.")
    print(json.dumps(dict(sha256=digest, pairs=args.pairs)), flush=True)
    for pair in range(args.pairs):
        for name in list(binaries)[::1 if pair % 2 == 0 else -1]:
            metrics = await measure(binaries[name], env, view)
            print(json.dumps(dict(pair=pair, arm=name, **metrics)), flush=True)
    require(await asyncio.to_thread(snapshot, env) == view, "Queue changed during comparison.")
    print(json.dumps(dict(status="completed")), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--pairs", type=int, choices=range(1, 11), default=4)
    options = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(asyncio.wait_for(compare(options), 90))
    except Check as error:
        sys.exit(str(error))
    except Exception:
        sys.exit("Private planner comparison failed.")
