"""Real-time synthetic speech replay against the preview-only Rust application.

Run on a test host from desktop/ with websockets installed. The first argument
is the app built with local-asr, followed by whisper weights, the python
executable from the Piper environment, and the Piper ONNX voice.
"""
import asyncio
import json
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys
import time

import websockets

CASES = [
    ("Open the calculator and open the editor on the left.",
     ["open_app.calculator", "open_app.editor", "snap_window.editor.left"]),
    ("Open the browser.", ["open_app.browser"]),
    ("Please bring up the calculator.", ["open_app.calculator"]),
    ("Switch back to the editor.", ["focus_app.editor"]),
    ("Move the editor to the right.", ["snap_window.editor.right"]),
    ("Maximize the browser.", ["snap_window.browser.maximize"]),
    ("What windows are open?", ["describe_desktop"]),
    ("Type in notes, remember to buy milk.", ["type_text.notes"]),
    ("Don't open the browser.", []),
    ("How do I open the calculator?", []),
    ("Maybe start the editor later.", []),
    ("The weather looks good today.", []),
]

# Additional short noun phrases, kept separate from the first twelve probes.
if os.getenv("RT_EVAL_EXTRA") == "1":
    CASES.extend([
        ("Please pull up the browser.", ["open_app.browser"]),
        ("Open the editor.", ["open_app.editor"]),
        ("Bring the calculator to the front.", ["focus_app.calculator"]),
        ("Place the browser on the left.", ["snap_window.browser.left"]),
        ("Please don't launch the editor.", []),
        ("I was reading a book.", []),
    ])


def synthesize(python, model):
    worker = Path(__file__).resolve().parents[1] / "speech/src/piper.py"
    with subprocess.Popen([python, "-I", "-u", worker, model, "4"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        assert proc.stdout.read(8) == b"RTPIPER1", "Piper did not become ready"
        for text, _ in CASES:
            encoded = text.encode()
            proc.stdin.write(struct.pack("<I", len(encoded)) + encoded)
            proc.stdin.flush()
            pcm = bytearray()
            while size := struct.unpack("<I", proc.stdout.read(4))[0]:
                pcm.extend(proc.stdout.read(size))
            assert pcm
            yield bytes(pcm) + bytes(-len(pcm) % 960 + 55 * 960)
        proc.stdin.close()


async def evaluate(url, fixtures):
    origin, _, token = url.strip().partition("/#token=")
    assert origin.startswith("http://127.0.0.1:") and token
    async with websockets.connect(origin.replace("http:", "ws:") + "/ws",
                                  origin=origin) as ws:
        async def send(**fields):
            await ws.send(json.dumps(fields))

        await send(type="auth", token=token)
        info = json.loads(await ws.recv())
        assert info["local_asr"] and not info["live"] and not info["agent"]
        counts = dict(exact=0, misses=0, incomplete=0, wrong=0, false_positives=0, early=0,
                      empty=0, multiple=0, stopped=0)
        for (text, expected), pcm in zip(CASES, fixtures, strict=True):
            await send(type="mic", enabled=True)
            # Drain the previous turn through the new microphone handshake.
            # A spoken Stop may already have disabled it before the last frame.
            while True:
                event = json.loads(await asyncio.wait_for(ws.recv(), 3))
                assert event["type"] not in {"error", "action", "transcript"}, event
                if event["type"] == "mic" and event["enabled"]:
                    break
            started = time.monotonic()
            actions, transcripts, timing = [], [], {"partials": []}
            pending, seen = set(), set()
            early = False

            async def receive():
                nonlocal early
                while True:
                    event = json.loads(await ws.recv())
                    ms = round((time.monotonic() - started) * 1000)
                    if event["type"] == "error":
                        raise RuntimeError(event["message"])
                    if event["type"] == "mic" and not event["enabled"]:
                        break
                    if event["type"] == "transcript":
                        timing.setdefault("first_text_ms", ms)
                        if event["final"]:
                            timing["final_ms"] = ms
                            transcripts.append(event["text"])
                        else:
                            timing["partials"].append([ms, event["text"]])
                    if event["type"] != "action":
                        continue
                    ident = event["id"]
                    if event["status"] in {"running", "approval"}:
                        assert ident not in seen, "repeated action or declined action executed"
                        seen.add(ident)
                        pending.add(ident)
                        timing.setdefault("first_action_ms", ms)
                        action = event["action"]
                        if action["kind"] in {"type_text", "inspect_ui", "activate_control"}:
                            assert transcripts and not event["early"] and event["status"] == "approval"
                        actions.append(".".join(action[k] for k in ("kind", "app", "layout") if k in action))
                        early |= event["early"]
                        if event["status"] == "approval":
                            assert not event["early"] and action["kind"] == "type_text"
                            await send(type="approve", id=event["id"], allow=False)
                    else:
                        assert event["status"] in {"done", "cancelled"}, event
                        pending.remove(ident)

            receive_task = asyncio.create_task(receive())
            for offset in range(0, len(pcm), 960):
                await asyncio.sleep(max(0, started + offset / 48000 - time.monotonic()))
                await ws.send(pcm[offset:offset + 960])
            # Keep collecting while the endpoint's last decode finishes.
            deadline = time.monotonic() + 2
            while (not transcripts or pending) and not receive_task.done() and time.monotonic() < deadline:
                await asyncio.sleep(0.02)
            stopped = (receive_task.done() and timing["partials"] and
                       timing["partials"][-1][1].strip(" .?!").lower() in {"stop", "cancel"})
            await send(type="mic", enabled=False)
            await asyncio.wait_for(receive_task, timeout=3)
            assert not pending, "incomplete action lifecycle"
            is_stop = text.strip(" .?!").lower() in {"stop", "cancel"}
            if stopped:
                counts["stopped"] += 1
            elif not any(transcripts):
                counts["empty"] += 1
            if len(transcripts) > 1:
                counts["multiple"] += 1
            recognized = (len(transcripts) == 1 and transcripts[0].strip() and
                          (not is_stop or transcripts[0].strip(" .?!").lower() in {"stop", "cancel"}))
            if actions == expected and (recognized or (stopped and is_stop)):
                counts["exact"] += 1
            elif not actions:
                counts["misses"] += 1
            elif len(actions) < len(expected) and actions == expected[:len(actions)]:
                counts["incomplete"] += 1
            elif not expected:
                counts["false_positives"] += 1
            else:
                counts["wrong"] += 1
            counts["early"] += int(early)
            print(json.dumps(dict(reference=text, heard=transcripts, expected=expected,
                                  actions=actions, early=early, **timing)), flush=True)
        print(json.dumps(dict(cases=len(CASES), **counts)))
        if counts["false_positives"] or counts["wrong"]:
            raise AssertionError("Unexpected action in preview")


if __name__ == "__main__":
    binary, whisper, python, voice, *comparisons = sys.argv[1:]
    audio = list(synthesize(python, voice))
    print(json.dumps(dict(pcm_sha256=hashlib.sha256(b"".join(audio)).hexdigest())))
    env = {k: v for k, v in os.environ.items() if not k.startswith(("RT_", "OPENAI_"))}
    # Piper generation varies across runs. Compare models on identical samples.
    for path in [whisper, *comparisons]:
        print(json.dumps(dict(model=Path(path).name)), flush=True)
        env["RT_WHISPER_MODEL"] = path
        app = subprocess.Popen([binary], env=env, text=True, stdout=subprocess.PIPE)
        try:
            url = next(line for line in app.stdout if line.startswith("http://"))
            asyncio.run(asyncio.wait_for(evaluate(url, audio), timeout=150))
        finally:
            app.terminate()
            app.wait(timeout=5)
