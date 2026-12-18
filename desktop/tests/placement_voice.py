"""Fixed synthetic Calculator launch, placement and question. Private preview only.

Generate the input on Debian using espeak-ng -v en-us -s 148 --stdout
"Open Calculator and move it left and explain gravity." and pipe through
sox -D -t wav - -t raw -r 24000 -c 1 -b 16 -e signed-integer -L place.pcm
Run like remote_action.py with a preview helper and this exact clip.
"""
import asyncio
from hashlib import sha256
import json
import logging
import os
from pathlib import Path
import re
import sys
import tempfile
from time import monotonic

from chrome_voice import event, session
from remote_action import Check, FRAME, PREVIEW, feed, require

EXPECTED = "open calculator and move it left and explain gravity".split()
STEPS = [{"kind": "open_app", "app": "calculator"},
         {"kind": "snap_window", "app": "calculator", "layout": "left"}]
CLIP = "22f30b8f87d52806564f32e750bd9666d0e2ce523322a2a34832cde7c61c6e12"


async def trial(ws, pcm, row, tts, live):
    require(tts and not live, "Must be in spoken preview.")
    await measure(ws, pcm, row)


async def check_followup(ws, row, ids, verify):
    """A second, fixed text turn. No more speech or provider calls allowed."""
    await ws.send('{"type":"tts","enabled":false}')
    start = monotonic()
    await ws.send('{"type":"text","text":"Move it to the top right.","final":true}')
    running, done, mic_off, reply = None, False, False, False
    target = {"kind": "snap_window", "app": "calculator", "layout": "top_right"}
    while True:
        item = await event(ws)
        if isinstance(item, bytes):
            require(not mic_off, "Late audio after follow-up.")
            continue
        at = round((monotonic() - start) * 1000, 2)
        kind = item["type"]
        if kind == "mic":
            require(not mic_off and not item["enabled"], "Expected mic release.")
            mic_off = True
        elif kind == "action":
            require(mic_off and not done and item["action"] == target, "Wrong follow-up target.")
            if running is None:
                require(item["status"] == "running" and item["id"] not in ids and not item["early"],
                        "Missing fresh follow-up dispatch.")
                running = item["id"]
                row["followup_ms"] = at
            else:
                require(item["id"] == running and item["status"] == "done", "Missing follow-up receipt.")
                if verify:
                    await verify("followup", item["detail"])
                else:
                    require(item["detail"] == PREVIEW, "Unexpected live result.")
                row["followup_done_ms"] = at
                done = True
        elif kind == "reply":
            require(done and not item.get("interrupted"), "Unexpected answer to follow-up.")
            reply |= bool(item["final"] and item["text"])
        elif kind == "state" and item["state"] == "idle":
            require(done and reply, "Follow-up did not complete.")
            return
        elif kind == "metric":
            require(item["label"] != "Model start", "Unexpected follow-up model request.")
        else:
            require(kind in ("state", "preview", "clear_audio", "transcript"), "Unexpected follow-up event.")


async def measure(ws, pcm, row, *, verify=None, interrupt=False, followup=False):
    """Time both stages. A live check supplies a separate native verifier."""
    start = monotonic()
    sender = asyncio.create_task(feed(ws, pcm + bytes(-len(pcm) % FRAME + 60 * FRAME), start))
    ids, done, listening = [], 0, False
    try:
        while True:
            item = await event(ws)
            at = round(1000 * (monotonic() - start), 2)
            if isinstance(item, bytes):
                require("answer_ms" in row and len(item) % 2 == 0, "Unexpected PCM.")
                if any(abs(sample) > 120 for sample in memoryview(item).cast("h")):
                    row.setdefault("pcm_ms", at)
            elif item["type"] == "transcript":
                require("final_ms" not in row, "Unexpected second utterance.")
                row.setdefault("first_transcript_ms", at)
                if item["final"]:
                    row.update(final_ms=at, recognized=re.findall("[a-z]+", item["text"].lower()) == EXPECTED)
                    sender.cancel()
                else:
                    row["partials"] += 1
            elif item["type"] == "action":
                require(done < len(STEPS) and item["action"] == STEPS[done], "Unexpected action.")
                name = "open" if done == 0 else "place"
                if item["status"] == "running":
                    require(done == len(ids) and item["id"] not in ids, "Repeated or concurrent step.")
                    ids.append(item["id"])
                    require(item["early"] == ("final_ms" not in row), "Wrong dispatch timing.")
                    row[name + "_ms"] = at
                else:
                    require(item["status"] == "done" and done < len(ids) and item["id"] == ids[done],
                            "Missing matching receipt.")
                    if verify is None:
                        require(item["detail"] == PREVIEW, "Missing preview detail.")
                    else:
                        await verify(name, item["detail"])
                    row[name + "_done_ms"] = at
                    done += 1
                    if interrupt:
                        require(done == 1 and "final_ms" not in row, "Missed interruption window.")
                        break
            elif item["type"] == "metric" and item["label"] == "Model start":
                require("final_ms" in row and "model_ms" not in row, "Unexpected planner request.")
                row["model_ms"] = at
            elif item["type"] == "reply":
                require("model_ms" in row and "reply_done_ms" not in row and not item.get("interrupted"),
                        "Unexpected reply.")
                if item["text"]:
                    row.setdefault("answer_ms", at)
                if item["final"]:
                    answer = item["text"].lower()
                    row.update(reply_done_ms=at, on_topic="calculator" not in answer
                               and any(word in answer for word in ("attract", "mass", "pull", "gravity")))
            elif item["type"] == "state" and item["state"] == "listening":
                listening = True
            else:
                require(item["type"] in ("state", "metric", "clear_audio", "preview"), "Unexpected event.")
            if done == 2 and listening and "reply_done_ms" in row and "pcm_ms" in row:
                break
    finally:
        sender.cancel()
        result, = await asyncio.gather(sender, return_exceptions=True)
        require(not isinstance(result, Exception), "PCM feed failed.")
    if followup:
        require(not interrupt and row["recognized"] and row["on_topic"], "Unverified first turn.")
        await check_followup(ws, row, ids, verify)
    stop = monotonic()
    await ws.send('{"type":"stop"}')
    first = await event(ws)
    while isinstance(first, bytes):
        first = await event(ws)
    require(first["type"] == "mic" and first["enabled"] is False, "Unexpected late event.")
    require((await event(ws))["type"] == "clear_audio", "Missing audio clear.")
    row["stop_clear_ms"] = round(1000 * (monotonic() - stop), 2)
    idle = await event(ws)
    require(idle["type"] == "state" and idle["state"] == "idle", "Missing Stop barrier.")
    if interrupt:
        require("place_ms" not in row and "model_ms" not in row, "Work started after Stop.")
        return
    require(row["recognized"] and row["on_topic"], "Speech or answer mismatch.")
    require(row["open_done_ms"] <= row["place_ms"] <= row["place_done_ms"] < row["final_ms"],
            "Expected both receipts before transcription ended.")


def recording(clip):
    require(clip.stat().st_size == 208022, "Expected fixed synthetic input.")
    pcm = clip.read_bytes()
    require(sha256(pcm).hexdigest() == CLIP, "Unrecognized synthetic input.")
    return pcm


async def run(helper, clip, row):
    pcm = recording(clip)
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    env = {key: os.environ[key] for key in ("RT_REMOTE_BASE_URL", "RT_REMOTE_MODEL", "RT_REMOTE_API_KEY")}
    match = re.fullmatch(r"http://127\.0\.0\.1:([1-9][0-9]{0,4})/v1", env["RT_REMOTE_BASE_URL"])
    require(match and int(match[1]) <= 65535 and env["RT_REMOTE_MODEL"] == "qwen", "Private Qwen only.")
    with tempfile.TemporaryDirectory() as home:
        env.update(HOME=home, RT_STATE_DIR=str(Path(home) / "tasks"))
        app = await asyncio.create_subprocess_exec(
            helper.resolve(strict=True), "--launcher", env=env, cwd=home, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            await asyncio.wait_for(session(app, pcm, row, True, trial=trial), 22)
        finally:
            app.stdin.close()
            try:
                await asyncio.wait_for(app.wait(), 4)
            finally:
                if app.returncode is None:
                    app.kill()
                    await app.wait()
        require(app.returncode == 0, "Helper failed to exit cleanly.")


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    data = dict(passed=False, partials=0)
    try:
        asyncio.run(run(Path(sys.argv[1]), Path(sys.argv[2]), data))
        data["passed"] = True
    except (Exception, KeyboardInterrupt) as exc:
        data["error"] = str(exc) if isinstance(exc, Check) else type(exc).__name__
    print(json.dumps(data))
    sys.exit(int(not data["passed"]))
