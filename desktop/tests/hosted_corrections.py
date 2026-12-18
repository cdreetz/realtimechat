"""Opt-in, billable hosted planner preview on six ideal synthetic transcripts.

Use the same RT_CHAT_* configuration as hosted_preview.py and pass --binary.
Each question or follow-up is sent as one final text update. No speech, tools
or background jobs. first_token_ms starts at send, final_to_token_ms at the
helper's transcript echo. Both end at the first nonempty streamed reply.
"""
import argparse
import asyncio
import logging
from pathlib import Path
import re
from time import monotonic
from unittest.mock import patch

import websockets

import hosted_preview as hosted
from continuous_voice import distribution, ms, report
from corrected_voice import CASES
from heldout_voice import answer_ok
from hosted_preview import Check, expect, require


async def ask(ws, number, case, rows):
    start = monotonic()
    await hosted.typed(ws, case.text.replace("|", " "), True)
    final = monotonic()
    await expect(ws, "metric")  # hosted.next_event exposes only Model start.
    prefix, first = "", None
    while True:
        event = await expect(ws, "reply")  # Reject every action or second plan.
        now = monotonic()
        text = event["text"]
        require(text and text.startswith(prefix), "Invalid streamed reply.")
        if event["final"]:
            require(first is not None, "Missing streamed reply.")
            break
        first = first or now
        prefix = text
    require((await hosted.next_event(ws, include_idle=True))["type"] == "state",
            "Unexpected activity after reply.")
    direct = answer_ok(text, case.target)
    linked = case.kind != "follow" or rows[-1]["hit"]
    rows.append(dict(turn=number, kind=case.kind, answer_hit=direct, hit=direct and linked,
                     first_token_ms=ms(start, first), final_to_token_ms=ms(final, first),
                     final_to_reply_ms=ms(final, now)))


async def session(proc, model, start):
    line = await asyncio.wait_for(proc.stdout.readline(), 10)
    link = re.fullmatch(rb"(http://127\.0\.0\.1:\d+)/#token=([A-Za-z0-9]{32,128})\n", line)
    require(link, "Private preview launch failed.")
    origin, token = (part.decode() for part in link.groups())
    async with websockets.connect("ws" + origin[4:] + "/ws", origin=origin,
                                  open_timeout=3, close_timeout=1) as ws:
        await hosted.send(ws, type="auth", token=token)
        info = await expect(ws, "ready")
        require(info["agent"] and info["tasks"] and info["model"] == model
                and all(info[key] is False for key in ("live", "remote", "server_tasks", "voice", "tts")),
                "Expected a text-only hosted planner in preview.")
        launch = hosted.elapsed(start)
        require((await expect(ws, "tasks"))["items"] == [], "Preview state was not empty.")
        prompts = [(n, case) for n, case in enumerate(CASES, 1) if case.kind in ("question", "follow")]
        require([case.kind for _, case in prompts] == ["question", "follow"] * 3
                and all(case.target and not case.actions for _, case in prompts), "Invalid preview profile.")
        rows = []
        for number, case in prompts:
            await asyncio.wait_for(ask(ws, number, case, rows), 25)
        return launch, rows


async def run(binary):
    # Reuse the launcher's HTTPS and credential allowlist, isolated state,
    # shutdown and overall timeout. Replace only its unrelated smoke steps.
    with patch.object(hosted, "session", session):
        launch, rows = await hosted.run(binary)
    for row in rows:
        report(**row)
    missed = [row["turn"] for row in rows if not row["hit"]]
    report(summary=True, status="failed" if missed else "passed", turns=len(rows), actions=0,
           failed_turns=missed, launcher_ready_ms=launch,
           scores={kind: [sum(r["hit"] for r in rows if r["kind"] == kind), 3]
                   for kind in ("question", "follow")},
           follow_answers=sum(r["answer_hit"] for r in rows if r["kind"] == "follow"),
           first_token_ms=distribution(rows, "first_token_ms"),
           final_to_token_ms=distribution(rows, "final_to_token_ms"),
           final_to_reply_ms=distribution(rows, "final_to_reply_ms"))
    return int(bool(missed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    logging.disable(logging.CRITICAL)
    try:
        raise SystemExit(asyncio.run(run(parser.parse_args().binary)))
    except Check as exc:
        report(status="failed", reason=str(exc))
    except asyncio.TimeoutError:
        report(status="failed", reason="Hosted preview timed out.")
    except Exception:
        report(status="failed", reason="Hosted preview failed.")
    raise SystemExit(1)
