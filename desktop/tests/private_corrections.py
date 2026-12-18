"""Compare isolated and continuous corrections on a private loopback planner.

From desktop/ set the three RT_REMOTE_* values for qwen on port 9041, then
run python3 tests/private_corrections.py --binary target/release/realtime-desktop.
This diagnostic only reports fixed synthetic text turns. Each trial opens a
new preview session. Exit 0 means valid measurement, 2 means incomplete.
"""
import argparse
import asyncio
from dataclasses import replace
import logging
import os
from pathlib import Path
import re
import tempfile
from time import monotonic

import websockets
from continuous_voice import distribution, local_env, report
from hosted_corrections import CASES, ask
from hosted_preview import elapsed, expect, require, send

# Verbatim single final transcripts from docs/correction-h200-espeak.jsonl.
# No log, previous response, tool turn or arbitrary file is sent to the model.
ESPEAK = {
    1: "The lease ends in March. Sorry, I meant June. So what month does it end?",
    2: "Which calendar months comes just after Nat 1?",
    4: "My interview is in Vienna. Actually it's in Madrid. So where is my interview?",
    5: "Which country am I going to for the interview?",
    9: "Our picnic is on Monday. Wait, it's on Thursday. So when is our picnic?",
    10: "What day of the week is two days later?",
}


async def session(proc, profile, start, turns):
    line = await asyncio.wait_for(proc.stdout.readline(), 8)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
    require(link, "launch")
    origin, token = (part.decode("ascii") for part in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await send(ws, type="auth", token=token)
        info = await expect(ws, "ready")
        require(info["model"] == "qwen"
                and all(info[k] is True for k in ("remote", "agent", "tasks", "voice", "tts"))
                and all(info[k] is False for k in ("live", "local_asr", "server_tasks")), "preview")
        launch = elapsed(start)
        require((await expect(ws, "tasks"))["items"] == [], "state")
        await send(ws, type="tts", enabled=False)
        rows = []
        for n in turns:
            case = CASES[n - 1]
            require(case.kind == ("question", "follow")[len(rows) % 2]
                    and case.target and not case.actions, "fixture")
            if profile == "espeak" or (profile == "punctuation" and n != 2):
                value = ESPEAK[n]
                if profile == "punctuation":
                    normalize = lambda x: re.findall(r"[a-z0-9]+", x.lower())
                    require(normalize(value) == normalize(case.text), "word mismatch")
                case = replace(case, text=value)
            # One typed final, one model start, streamed answer, idle. Any
            # action or unexpected event (including PCM) fails the trial.
            await asyncio.wait_for(ask(ws, n, case, rows), 15)
        return launch, rows


async def trial(binary, profile, turns, repeat):
    with tempfile.TemporaryDirectory() as home:
        env = local_env(home, remote=True)
        require(env["RT_REMOTE_BASE_URL"].rstrip("/") == "http://127.0.0.1:9041/v1"
                and env["RT_REMOTE_MODEL"] == "qwen", "private")
        start = monotonic()
        proc = await asyncio.create_subprocess_exec(
            str(binary.resolve(strict=True)), "--launcher", env=env, stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL)
        try:
            launch, rows = await asyncio.wait_for(session(proc, profile, start, turns), 60)
            proc.stdin.close()
            require(await asyncio.wait_for(proc.wait(), 5) == 0, "shutdown")
        finally:
            if proc.returncode is None:
                proc.kill()
                await asyncio.wait_for(proc.wait(), 3)
    for row in rows:
        report(profile=profile, isolated=len(turns) == 2, repeat=repeat, **row)
    missed = [r["turn"] for r in rows if not r["hit"]]
    report(profile=profile, isolated=len(turns) == 2, repeat=repeat, turns=turns,
           summary=True, actions=0, failed_turns=missed, launcher_ready_ms=launch,
           scores={k: [sum(r["hit"] for r in rows if r["kind"] == k), len(turns) // 2]
                   for k in ("question", "follow")},
           follow_answers=sum(r["answer_hit"] for r in rows if r["kind"] == "follow"),
           first_token_ms=distribution(rows, "first_token_ms"),
           final_to_token_ms=distribution(rows, "final_to_token_ms"),
           final_to_reply_ms=distribution(rows, "final_to_reply_ms"))


async def run(binary):
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = "*"
    for repeat in range(1, 4):
        for profile in ("clean", "punctuation", "espeak"):
            groups = [list(ESPEAK), [1, 2], [4, 5], [9, 10]]
            for turns in groups if repeat % 2 else reversed(groups):
                await trial(binary, profile, turns, repeat)
    report(status="completed")
    return 0


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    cli = argparse.ArgumentParser()
    cli.add_argument("--binary", type=Path, default=Path("target/release/realtime-desktop"))
    try:
        raise SystemExit(asyncio.run(run(cli.parse_args().binary)))
    except Exception:
        report(status="incomplete")
        raise SystemExit(2) from None
